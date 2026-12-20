"""Turn a presented key into an `AuthenticatedKey`, or an `AuthError`."""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from sqlalchemy.orm import Session
from agentic_suite.agents import keys
from agentic_suite.agents.models import AgentApiKey

ENV_KEY_ID = 'env'

@dataclass(frozen=True)
class AuthenticatedKey:
    id: str
    label: str
    allow_writes: bool
    is_admin: bool
    team_id: str | None
    rate_limit_per_minute: int
    daily_run_limit: int


class AuthError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def legacy_key(settings: Any) -> AuthenticatedKey:
    return AuthenticatedKey(
        id = ENV_KEY_ID,
        label = ENV_KEY_ID,
        allow_writes = True,
        is_admin = True,
        team_id = None,
        rate_limit_per_minute = settings.agent_rate_limit_per_minute,
        daily_run_limit = settings.agent_daily_run_limit
    )

def key_from_row(row: AgentApiKey, settings: Any) -> AuthenticatedKey:
    def pick(own: int | None, default: int) -> int:
        return default if own is None else own

    return AuthenticatedKey(
        id = row.id,
        label = row.label,
        allow_writes = bool(row.allow_writes),
        is_admin = bool(row.is_admin),
        team_id = row.team_id,
        rate_limit_per_minute = pick(row.rate_limit_per_minute, settings.agent_rate_limit_per_minute),
        daily_run_limit = pick(row.daily_run_limit, settings.agent_daily_run_limit)
    )

def authenticate_request(session: Session, presented: str | None, settings: Any, *, now: datetime | None = None) -> AuthenticatedKey:
    if presented:
        env_key = settings.agent_api_key

        if env_key and keys.secrets_equal(presented, env_key):
            return legacy_key(settings)

        row = keys.authenticate(session, presented, now=now)

        if row is not None:
            return key_from_row(row, settings)

    if not settings.agent_api_key and not keys.has_active_keys(session):
        raise AuthError(503, 'Agent endpoint disabled: no API keys are configured.')

    raise AuthError(401, 'Invalid or missing X-Agent-Key header.')