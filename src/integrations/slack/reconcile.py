from __future__ import annotations
import argparse
import asyncio
import aiohttp
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Any, Literal
from slack_sdk.errors import SlackApiError
from agentic_suite.integrations.slack import attempts
from agentic_suite.integrations.slack.models import SlackPostAttempt

CLOCK_SKEW_MARGINS = timedelta(seconds=5)
HISTORY_PAGE_SIZE = 200
HISTORY_MAX_SIZE = 3
CHANNEL_PAGE_SIZE = 200
CHANNEL_MAX_PAGES = 10

Kind = Literal['found', 'absent', 'inconclusive']

@dataclass(frozen=True)
class Verdict:
    kind: Kind
    ts: str | None = None
    channel_id: str | None = None
    reason: str | None = None


_channel_ids: dict[tuple[str, str], str] = {}

def remember_channel(team_id: str, channel: str, channel_id: str | None) -> None:
    if channel_id:
        _channel_ids[(team_id, channel)] = channel_id

def forget_channels() -> None:
    _channel_ids.clear()

def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)

def _is_ours(message: dict[str, Any], bot_user_id: str | None, bot_id: str | None) -> bool:
    if bot_user_id and message.get('user') == bot_user_id:
        return True

    return bool(bot_id and message.get('bot_id') == bot_id)

async def _find_channel_id(client: Any, channel: str) -> str | None:
    name = channel.lstrip('#')
    cursor: str | None = None

    for _ in range(CHANNEL_MAX_PAGES):
        kwargs: dict[str, Any] = {
            'types': 'public_channel',
            'exclude_archived': True,
            'limit': CHANNEL_PAGE_SIZE
        }

        if cursor:
            kwargs['cursor'] = cursor

        page = await client.conversations_list(**kwargs)

        for candidate in page.get('channels', []):
            if candidate.get('name') == name:
                return candidate.get('id')

        cursor = (page.get('response_metadata') or {}).get('next_cursor')
        if not cursor:
            return None

    return None

async def _reconcile(client: Any, attempt: SlackPostAttempt) -> Verdict:
    channel_id = (
        attempt.channel_id
        or _channel_ids.get((attempt.team_id, attempt.channel))
        or await _find_channel_id(client, attempt.channel)
    )

    if channel_id is None:
        return Verdict('inconclusive', reason='channel_unresolved')

    identity = await client.auth_test()
    bot_user_id, bot_id = identity.get('user_id'), identity.get('bot_id')

    if not bot_user_id or not bot_id:
        return Verdict('inconclusive', reason='bot_identity_unknown')

    oldest = (_aware(attempt.first_seen_at) - CLOCK_SKEW_MARGINS).timestamp()
    matches: list[dict[str, Any]] = []
    own_messages = 0
    cursor: str | None = None
    truncated = False

    for _ in range(HISTORY_MAX_SIZE):
        kwargs: dict[str, Any] = {
            'channel': channel_id,
            'oldest': f'{oldest:.6f}',
            'limit': HISTORY_PAGE_SIZE
        }

        if cursor:
            kwargs['cursor'] = cursor
        
        page = await client.conversations_history(**kwargs)

        for message in page.get('messages', []):
            if not _is_ours(message, bot_user_id, bot_id):
                continue
            own_messages += 1
            if attempts.text_fingerprint(message.get('text', '')) == attempt.text_sha256:
                matches.append(message)

        cursor = (page.get('response_metadata') or {}).get('next_cursor')
        truncated = bool(page.get('has_more') and cursor)

        if not truncated:
            break

    if matches:
        first = min(matches, key=lambda message: float(message['ts']))
        return Verdict('found', ts=first['ts'], channel_id=channel_id)
    if truncated:
        return Verdict('inconclusive', reason='history_truncated')
    if own_messages:
        return Verdict('inconclusive', reason='other_messages_from_this_bot')

    return Verdict('absent', channel_id=channel_id)

async def reconcile(client: Any, attempt: SlackPostAttempt) -> Verdict:
    try:
        return await _reconcile(client, attempt)
    except SlackApiError as exc:
        error = exc.response.get('error') if exc.response is not None else None
        return Verdict('inconclusive', reason=error or 'slack_api_error')
    except (asyncio.TimeoutError, aiohttp.ClientError) as exc:
        return Verdict('inconclusive', reason=type(exc).__name__)

# CLI
async def _sweep(session: Any, minutes: int) -> None:
    from agentic_suite.integrations.slack.oauth import get_valid_token
    from agentic_suite.integrations.slack.tools import default_slack_client

    rows = attempts.unresolved(session, older_than=timedelta(minutes=minutes))

    if not rows:
        print('Nothing unresolved.')

    for row in rows:
        try:
            token = get_valid_token(session, row.team_id)
        except Exception as exc:
            print(f'{row.id} {row.channel}: skipped ({type(exc).__name__})')
            continue

        verdict = await reconcile(default_slack_client(token), row)

        if verdict.kind == 'found':
            attempts.mark_delivered(session, row, ts=verdict.ts, channel_id=verdict.channel_id)
        elif verdict.kind == 'absent':
            attempts.mark_failed(session, row, 'verified_not_delivered')

        print(f'{row.id} {row.channel}: {verdict.kind}' + (f' ({verdict.reason})' if verdict.reason else ''))

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Slack post attempts: inspect and reconcile.')
    commands = parser.add_subparsers(dest='command', required=True)
    show = commands.add_parser('list', help='Show attempts with no clear outcome.')
    show.add_argument('--minutes', type=int, default=5)
    sweep = commands.add_parser('sweep', help='Check unresolved attempts against the channel history.')
    sweep.add_argument('--minutes', type=int, default=5)
    prune = commands.add_parser('prune', help='Delete attempt records older than N days.')
    prune.add_argument('--days', type=int, required=True)
    args = parser.parse_args(argv)

    from agentic_suite.db import get_session_factory

    with get_session_factory()() as session:
        if args.command == 'list':
            rows = attempts.unresolved(session, older_than=timedelta(minutes=args.minutes))

            if not rows:
                print('Nothing unresolved.')
            
            for row in rows:
                print(
                    f'{row.id}  {row.status:<8} attempts={row.attempts} {row.channel}'
                    f'team={row.team_id} last_error={row.last_error or "-"} updated={row.updated_at}'
                )
        elif args.command == 'sweep':
            asyncio.run(_sweep(session, args.minutes))
        else:
            if args.days < 1:
                parser.error('--days must be at least 1')
            
            deleted = attempts.prune_attempts(session, older_than_days=args.days)
            print(f'Deleted {deleted} attempt records older than {args.days} days.')

if __name__ == '__main__':
    main()