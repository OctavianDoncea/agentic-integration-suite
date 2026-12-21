"""Rate limits for /agent/run, and the audit log. Two limits per key: per minute and per day."""

from __future__ import annotations
import json
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from sqlalchemy.orm import Session
from agentic_suite.agents import run_store
from agentic_suite.agents.auth import AuthenticatedKey

audit_log = logging.getLogger('agent.audit')

def log_event(event: str, **fields: Any) -> None:
    audit_log.info(json.dumps({'event': event, **fields}, default=str))

@dataclass(frozen=True)
class WindowResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: float


class SlidingWindowLimiter:
    def __init__(self, *, window_seconds: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self._window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str, limit: int) -> WindowResult:
        now = self._clock()
        hits = self._hits.setdefault(key, deque())

        while hits and hits[0] <= now - self._window:
            hits.popleft()

        if len(hits) >= limit:
            return WindowResult(False, limit, 0, max(0.0, hits[0] + self._window - now))

        hits.append(now)
        return WindowResult(True, limit, limit - len(hits), 0.0)


class RateLimitExceeded(Exception):
    def __init__(self, scope: str, limit: int, retry_after: float) -> None:
        super().__init__(f'{scope} limit of {limit} reached')
        self.scope = scope
        self.limit = limit
        self.retry_after_seconds = max(1, math.ceil(retry_after))

    def detail(self) -> dict[str, Any]:
        return {
            'error': 'rate_limited' if self.scope == 'minute' else 'daily_limit_reached',
            'limit': self.limit,
            'retry_after_seconds': self.retry_after_seconds
        }


@dataclass(frozen=True)
class Admitted:
    minute_limit: int | None
    minute_remaining: int | None
    daily_limit: int | None
    daily_remaining: int | None


def enforce_limits(session: Session, key: AuthenticatedKey, limiter: SlidingWindowLimiter, *, now: datetime | None = None) -> Admitted:
    minute_limit = key.rate_limit_per_minute or None
    minute_remaining = None

    if minute_limit:
        result = limiter.check(key.id, minute_limit)

        if not result.allowed:
            raise RateLimitExceeded('minute', minute_limit, result.retry_after)

        minute_remaining = result.remaining

    daily_limit = key.daily_run_limit or None
    daily_remaining = None

    if daily_limit:
        moment = now or datetime.now(timezone.utc)
        day_start = moment.replace(hour=0, minute=0, second=0, microsecond=0)
        used = run_store.count_runs_since(session, key.id, day_start)

        if used >= daily_limit:
            next_midnight = day_start + timedelta(days=1)
            raise RateLimitExceeded('day', daily_limit, (next_midnight - moment).total_seconds())
        
        daily_remaining = daily_limit - used - 1

    return Admitted(minute_limit, minute_remaining, daily_limit, daily_remaining)