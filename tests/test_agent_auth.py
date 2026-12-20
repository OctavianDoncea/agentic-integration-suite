from __future__ import annotations
import pytest
from agentic_suite.agents.auth import AuthError, authenticate_request
from agentic_suite.agents.keys import create_key, secrets_equal
from agentic_suite.config import get_settings

ENV_KEY = 'test-agent-key'

def test_secrets_equal_accepts_matching_values_and_rejects_other_lengths():
    assert secrets_equal(ENV_KEY, ENV_KEY)
    assert not secrets_equal('wrong', ENV_KEY)
    assert not secrets_equal('x' * 64, ENV_KEY)
    assert not secrets_equal('', ENV_KEY)

def test_wrong_length_env_key_is_unauthorized_not_an_error(slack_session, monkeypatch):
    monkeypatch.setenv('AGENT_API_KEY', ENV_KEY)
    get_settings.cache_clear()
    settings = get_settings()

    with pytest.raises(AuthError) as exc_info:
        authenticate_request(slack_session, 'short', settings)

    assert exc_info.value.status_code == 401

def test_matching_env_key_authenticates(slack_session, monkeypatch):
    monkeypatch.setenv('AGENT_API_KEY', ENV_KEY)
    get_settings.cache_clear()

    key = authenticate_request(slack_session, ENV_KEY, get_settings())

    assert key.id == 'env'
    assert key.is_admin is True

def test_wrong_length_stored_key_is_unauthorized(slack_session, monkeypatch):
    monkeypatch.setenv('AGENT_API_KEY', '')
    get_settings.cache_clear()
    create_key(slack_session, label='runner')

    with pytest.raises(AuthError) as exc_info:
        authenticate_request(slack_session, 'abcd.not-the-secret', get_settings())

    assert exc_info.value.status_code == 401
