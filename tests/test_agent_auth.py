from __future__ import annotations
from types import SimpleNamespace
import pytest
from agentic_suite.agents.auth import AuthError, authenticate_request, key_from_row, legacy_key
from agentic_suite.agents.keys import create_key, revoke_key

SETTINGS = SimpleNamespace(agent_api_key=None, agent_rate_limit_per_minute=10, agent_daily_run_limit=200)
WITH_ENV_KEY = SimpleNamespace(agent_api_key='legacy-secret', agent_rate_limit_per_minute=10, agent_daily_run_limit=200)

def test_the_legacy_key_is_an_admin_key_with_default_limits(slack_session):
    key = authenticate_request(slack_session, 'legacy-secret', WITH_ENV_KEY)

    assert (key.id, key.label) == ('env', 'env')
    assert key.allow_writes and key.is_admin
    assert (key.rate_limit_per_minute, key.daily_run_limit) == (10, 200)

def test_a_database_key_carries_its_own_permissions_and_limits(slack_session):
    _, full = create_key(slack_session, label='demo', allow_writes=True, team_id='T1', rate_limit_per_minute=3, daily_run_limit=0)
    key = authenticate_request(slack_session, full, SETTINGS)

    assert key.label == 'demo'
    assert key.allow_writes and not key.is_admin
    assert key.team_id == 'T1'
    assert (key.rate_limit_per_minute, key.daily_run_limit) == (3, 0)  # 0 stays 0: unlimited

def test_unset_limits_fall_back_to_the_deployment_defaults(slack_session):
    row, _ = create_key(slack_session, label='demo')
    key = key_from_row(row, SETTINGS)

    assert (key.rate_limit_per_minute, key.daily_run_limit) == (10, 200)

def test_nothing_configured_is_a_503(slack_session):
    with pytest.raises(AuthError) as caught:
        authenticate_request(slack_session, 'anything', SETTINGS)
    assert caught.value.status_code == 503

def test_a_wrong_key_is_a_401_once_any_key_exists(slack_session):
    create_key(slack_session, label='demo')

    for presented in (None, '', 'wrong', 'aaaaaaaaaaaa.wrong'):
        with pytest.raises(AuthError) as caught:
            authenticate_request(slack_session, presented, SETTINGS)
        assert caught.value.status_code == 401

def test_a_wrong_key_is_a_401_when_the_legacy_key_is_set(slack_session):
    with pytest.raises(AuthError) as caught:
        authenticate_request(slack_session, 'wrong', WITH_ENV_KEY)
    assert caught.value.status_code == 401

def test_revoking_the_only_key_returns_to_503(slack_session):
    _, full = create_key(slack_session, label='demo')
    revoke_key(slack_session, 'demo')

    with pytest.raises(AuthError) as caught:
        authenticate_request(slack_session, full, SETTINGS)
    assert caught.value.status_code == 503

def test_legacy_key_function_reads_settings():
    assert legacy_key(WITH_ENV_KEY).daily_run_limit == 200