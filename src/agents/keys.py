"""API keys for /agent/run: creating, authenticating, revoking, listing"""

from __future__ import annotations
import argparse
import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from agentic_suite.agents.models import AgentApiKey

LABEL_PATTERN = re.compile(r'^[a-z0-9][a-z0-9_-]{1,62}$')
KEY_ID_BYTES = 6
MAX_ID_CHARS = 16
TOUCH_INTERVAL = timedelta(seconds=60)

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)

def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)

def hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode('utf-8')).hexdigest()

def secrets_equal(left: str, right: str) -> bool:
    """Constant time compare that stays defined when the two values differ in length."""
    return hmac.compare_digest(hash_secret(left), hash_secret(right))

_DUMMY_HASH = hash_secret('not-a-real-secret')

def parse_key(presented: str) -> tuple[str, str] | None:
    key_id, dot, secret = presented.partition('.')
    if not dot or not key_id or not secret or len(key_id) > MAX_ID_CHARS:
        return None

    return key_id, secret

def create_key(session: Session, *, label: str, allow_writes: bool = False, is_admin: bool = False, team_id: str | None = None, rate_limit_per_minute: int | None = None, daily_run_limit: int | None = None, now: datetime | None = None) -> tuple[AgentApiKey, str]:
    """Create a key. Returns the row and the full key, which is never shown again."""
    if not LABEL_PATTERN.fullmatch(label):
        raise ValueError("Label must be 2-63 characters of a-z, 0-9, '-' or '_', starting with a letter or digit.")
    if session.scalar(select(AgentApiKey.id).where(AgentApiKey.label == label)) is not None:
        raise ValueError(f'A key labelled {label!r} already exists. Labels are never reused.')
    
    for name, value in (('rate limit', rate_limit_per_minute), ('daily limit', daily_run_limit)):
        if value is not None and value < 0:
            raise ValueError(f"The {name} can't be negative (use 0 for unlimited).")

    key_id = secrets.token_hex(KEY_ID_BYTES)
    secret = secrets.token_urlsafe(32)
    row = AgentApiKey(
        id = key_id,
        label = label,
        key_hash = hash_secret(secret),
        allow_writes = allow_writes,
        is_admin = is_admin,
        team_id = team_id,
        rate_limit_per_minute = rate_limit_per_minute,
        daily_run_limit = daily_run_limit,
        created_at = now or _utcnow()
    )
    session.add(row)
    session.commit()

    return row, f'{key_id}.{secret}'

def authenticate(session: Session, presented: str, *, now: datetime | None = None) -> AgentApiKey | None:
    now = now or _utcnow()
    parsed = parse_key(presented)
    row = session.get(AgentApiKey, parsed[0]) if parsed else None
    secret = parsed[1] if parsed else ''
    expected = row.key_hash if row is not None else _DUMMY_HASH
    matches = secrets_equal(hash_secret(secret), expected)

    if row is None or not matches or row.revoked_at is not None:
        return None

    last = row.last_used_at

    if last is None or now - _aware(last) > TOUCH_INTERVAL:
        row.last_used_at = now
        session.commit()

    return row

def has_active_keys(session: Session) -> bool:
    count = session.scalar(select(func.count()).select_from(AgentApiKey).where(AgentApiKey.revoked_at.is_(None)))
    return bool(count)

def revoke_key(session: Session, label: str, *, now: datetime | None = None) -> bool:
    row = session.scalar(select(AgentApiKey).where(AgentApiKey.label == label))

    if row is None or row.revoked_at is not None:
        return False

    row.revoked_at = now or _utcnow()
    session.commit()

    return True

def list_keys(session: Session) -> list[AgentApiKey]:
    return list(session.scalars(select(AgentApiKey).order_by(AgentApiKey.created_at)))

# CLI
def _limit(value: int | None) -> str:
    return 'default' if value is None else ('unlimited' if value == 0 else str(value))

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Manage /agent/run API keys.')
    commands = parser.add_subparsers(dest='command', required=True)

    create = commands.add_parser('create', help='Create a key. The key is shown once.')
    create.add_argument('--label', required=True)
    create.add_argument('--allow_writes', action='store_true', help='May send allow_writes=True.')
    create.add_argument('--admin', action='store_true', help='May read every run, not just its own.')
    create.add_argument('--team', default=None, help='Bind the key to one Slack workspace id.')
    create.add_argument('--rpm', type=int, default=None, help='Requests per minute (0 = unlimited).')
    create.add_argument('--daily', type=int, default=None, help='Runs per day (0 = unlimited).')

    commands.add_parser('list', help='List keys. Secrets are never stored, so never shown.')

    revoke = commands.add_parser('revoke', help='Revoke a key by label.')
    revoke.add_argument('--label', required=True)

    args = parser.parse_args(argv)

    from agentic_suite.db import get_session_factory

    with get_session_factory()() as session:
        if args.command == 'create':
            try:
                row, key = create_key(
                    session,
                    label = args.label,
                    allow_writes = args.allow_writes,
                    is_admin = args.admin,
                    team_id = args.team,
                    rate_limit_per_minute = args.rpm,
                    daily_run_limit = args.daily,
                )
            except ValueError as exc:
                parser.error(str(exc))

            print(f'Created key {row.label!r} (id {row.id}).')
            print("Copy it now. It can't be shown again:\n")
            print(key)
        elif args.command == 'list':
            rows = list_keys(session)

            if not rows:
                print('No keys.')
            for row in rows:
                state = 'revoked' if row.revoked_at else 'active'
                last = _aware(row.last_used_at).isoformat() if row.last_used_at else 'never'
                print(
                    f'{row.id}  {row.label:<20} {state:<8} writes={row.allow_writes!s:<5} '
                    f"admin={row.is_admin!s:<5} team={row.team_id or '-':<12} "
                    f'rpm={_limit(row.rate_limit_per_minute)} daily={_limit(row.daily_run_limit)} '
                    f'last_used={last}'
                )
        else:
            if revoke_key(session, args.label):
                print(f'Revoked {args.label!r}.')
            else:
                print(f'No active key labelled {args.label!r}.')

if __name__ == '__main__':
    main()