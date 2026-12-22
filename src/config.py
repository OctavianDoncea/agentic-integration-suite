from __future__ import annotations
import os
from functools import lru_cache
from typing import Literal
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    groq_api_key: str = Field(min_length=1)
    slack_client_id: str = Field(min_length=1)
    slack_client_secret: str = Field(min_length=1)
    slack_signing_secret: str = Field(min_length=1)
    database_url: str = Field(min_length=1)
    slack_token_encryption_key: str = Field(
        min_length=1,
        description='Fernet key for encrypting Slack tokens at rest. Generate with: '
        'python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"'
    )

    groq_model_smoke: str = "openai/gpt-oss-20b"
    groq_model_full: str = "openai/gpt-oss-120b"
    app_base_url: str = "http://localhost:8000"
    slack_bot_scopes: str = "chat:write,channels:read,channels:history"
    slack_fault_lose_response: bool = False
    environment: Literal["development", "ci", "production"] = "development"
    log_level: str = "INFO"
    sql_echo: bool = False
    oauth_state_ttl_seconds: int = 600

    agent_api_key: str | None = None
    agent_model: str | None = None
    default_slack_team_id: str | None = None

    cohere_api_key: str | None = None
    cohere_thinking: str | None = None
    openai_compat_base_url: str | None = None
    openai_compat_api_key: str | None = None
    openai_compat_adapt_schema: bool = False

    agent_run_store_content: bool = True
    agent_rate_limit_per_minute: int = 10
    agent_daily_run_limit: int = 200

    @field_validator("app_base_url")
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @property
    def slack_redirects_uri(self) -> str:
        return f"{self.app_base_url}/slack/oauth/callback"

    @property
    def scope_list(self) -> list[str]:
        return [s.strip() for s in self.slack_bot_scopes.split(",") if s.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(_env_file=os.environ.get('AGENTIC_SUITE_ENV_FILE', '.env'))