"""Records of Slack post attempts: the intent, written down before the send."""

from __future__ import annotations
import hashlib
import html
import re
import uuid
from datetime import datetime, timezone, timedelta
from typing import Any
from sqlalchemy import select, delete
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from agentic_suite.integrations.slack.models import SlackPostAttempt

PENDING = 'pending'
DELIVERED = 'delivered'
UNKNOWN = 'unknown'
FAILED = 'failed'

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)

_WRAPPED_URL = re.compile(r'<(https?://[^>|\s]+)(?:\|[^>]*)?>')

def normalize_text(text: str) -> str:
    text = _WRAPPED_URL.sub(r'\1', text)
    return ' '.join(html.unescape(text).split())

def text_fingerprint(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode('utf-8')).hexdigest()

def idempotency_key(scope: str, team_id: str, channel: str, text: str) -> str:
    parts = [scope, team_id, channel, normalize_text(text)]
    return hashlib.sha256('\x1f'.join(parts).encode('utf-8')).hexdigest()

def begin_attempt(session: Session, *, key: str, team_id: str, channel: str, text: str, run_id: str | None, now: datetime | None = None) -> tuple[SlackPostAttempt, bool]:
    existing = session.scalar(select(SlackPostAttempt).where(SlackPostAttempt.idempotency_key == key))

    if existing is not None:
        return existing, False

    moment = now or _utcnow()
    row = SlackPostAttempt(
        id = uuid.uuid4().hex,
        idempotency_key = key,
        team_id = team_id,
        channel = channel,
        text_sha256 = text_fingerprint(text),
        status = PENDING,
        attempts = 0,
        run_id = run_id,
        created_at = moment,
        updated_at = moment
    )
    session.add(row)

    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        winner = session.scalar(select(SlackPostAttempt).where(SlackPostAttempt.idempotency_key == key))

        if winner is None:
            raise

        return winner, False

    return row, True

def _save(session: Session, row: SlackPostAttempt, now: datetime | None = None, **changes: Any) -> None:
    for name, value in changes.items():
        setattr(row, name, value)

    row.updated_at = now or _utcnow()
    session.commit()

def record_send(session: Session, row: SlackPostAttempt, *, now: datetime | None = None) -> None:
    moment = now or _utcnow()
    _save(session, row, moment, status=PENDING, attempts=(row.attempts or 0) + 1, last_seen_at=moment, first_seen_at=row.first_seen_at or moment)

def mark_delivered(session: Session, row: SlackPostAttempt, *, ts: str | None, channel_id: str | None, now: datetime | None = None) -> None:
    _save(session, row, now, status=DELIVERED, slack_ts=ts, channel_id=channel_id, last_error=None)

def mark_unknown(session: Session, row: SlackPostAttempt, reason: str | None, *, now: datetime | None = None) -> None:
    _save(session, row, now, status=UNKNOWN, last_error=(reason or '')[:64] or None)

def mark_failed(session: Session, row: SlackPostAttempt, error: str | None, *, now: datetime | None = None) -> None:
    _save(session, row, now, status=FAILED, last_error=(error or '')[:64] or None)

def delivered_result(row: SlackPostAttempt) -> dict[str, Any]:
    return {'ok': True, 'channel_id': row.channel_id, 'ts': row.slack_ts}

def unresolved(session: Session, *, older_than: timedelta, now: datetime | None = None) -> list[SlackPostAttempt]:
    cutoff = (now or _utcnow()) - older_than
    query = (
        select(SlackPostAttempt)
        .where(
            SlackPostAttempt.status.in_([PENDING, UNKNOWN]),
            SlackPostAttempt.attempts > 0,
            SlackPostAttempt.updated_at < cutoff
        )
        .order_by(SlackPostAttempt.updated_at)
    )

    return list(session.scalars(query))

def prune_attempts(session: Session, *, older_than_days: int, now: datetime | None = None) -> int:
    cutoff = (now or _utcnow()) - timedelta(days=older_than_days)
    result = session.execute(delete(SlackPostAttempt).where(SlackPostAttempt.updated_at < cutoff))
    session.commit()

    return result.rowcount or 0