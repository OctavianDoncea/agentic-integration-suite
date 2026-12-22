from __future__ import annotations
import re
import pytest
from datetime import datetime, timedelta, timezone
from agentic_suite.agents import keys
from agentic_suite.agents.keys import authenticate, create_key, has_active_keys, list_keys, parse_key, revoke_key

NOW = datetime(2026, 11, 4, 12, 0, tzinfo=timezone.utc)
KEY_SHAPE = r'^[0-9a-f]{12}\.[A-Za-z0-9_-]{43}$'

def test_a_created_key_authenticates_and_only_a_hash_is_stored(slack_session):
    row, key = create_key(slack_session, label='demo', now=NOW)

    assert re.fullmatch(KEY_SHAPE, key)
    secret = key.split('.')[1]
    assert len(row.key_hash) == 64 and secret not in row.key_hash
    assert authenticate(slack_session, key, now=NOW).id == row.id

def test_new_keys_are_least_privileged(slack_session):
    row, _ = create_key(slack_session, label='demo')

    assert (row.allow_writes, row.is_admin, row.team_id) == (False, False, None)
    assert (row.rate_limit_per_minute, row.daily_run_limit) == (None, None)

@pytest.mark.parametrize('presented', ['', 'nodot', '.secret', 'id.', 'x' * 40 + '.secret', 'abc.def.ghi'])
def test_malformed_keys_are_rejected(slack_session, presented):
    create_key(slack_session, label='demo')
    assert authenticate(slack_session, presented) is None

def test_a_wrong_secret_for_a_real_id_is_rejected(slack_session):
    row, _ = create_key(slack_session, label='demo')
    assert authenticate(slack_session, f'{row.id}.not-the-secret') is None

def test_an_unknown_id_is_rejected(slack_session):
    assert authenticate(slack_session, 'aaaaaaaaaaaa.whatever') is None

def test_a_revoked_key_no_longer_authenticates(slack_session):
    row, key = create_key(slack_session, label='demo')

    assert revoke_key(slack_session, 'demo', now=NOW) is True
    assert authenticate(slack_session, key) is None
    assert revoke_key(slack_session, 'demo') is False
    assert revoke_key(slack_session, 'nobody') is False

def test_labels_are_unique_and_validated(slack_session):
    create_key(slack_session, label='demo')

    with pytest.raises(ValueError, match='already exists'):
        create_key(slack_session, label='demo')
    for bad in ['Demo', 'a', 'has space', '-leading']:
        with pytest.raises(ValueError):
            create_key(slack_session, label=bad)

def test_limits_cannot_be_negative(slack_session):
    with pytest.raises(ValueError):
        create_key(slack_session, label='demo', rate_limit_per_minute=-1)
    with pytest.raises(ValueError):
        create_key(slack_session, label='demo', daily_run_limit=-1)

def test_last_used_is_written_at_most_once_a_minute(slack_session):
    row, key = create_key(slack_session, label='demo', now=NOW - timedelta(days=1))

    authenticate(slack_session, key, now=NOW)
    first = row.last_used_at.replace(tzinfo=timezone.utc)
    assert first == NOW

    authenticate(slack_session, key, now=NOW + timedelta(seconds=10))
    assert row.last_used_at.replace(tzinfo=timezone.utc) == NOW

    authenticate(slack_session, key, now=NOW + timedelta(minutes=2))
    assert row.last_used_at.replace(tzinfo=timezone.utc) == NOW + timedelta(minutes=2)

def test_has_active_keys_ignores_revoked_ones(slack_session):
    assert has_active_keys(slack_session) is False
    create_key(slack_session, label='demo')
    assert has_active_keys(slack_session) is True
    revoke_key(slack_session, 'demo')
    assert has_active_keys(slack_session) is False

def test_parse_key():
    assert parse_key('abc.def') == ('abc', 'def')
    assert parse_key('abc.def.ghi') == ('abc', 'def.ghi')
    assert parse_key('nodot') is None

def test_the_cli_creates_lists_and_revokes(slack_session_factory, monkeypatch, capsys):
    monkeypatch.setattr('agentic_suite.db.get_session_factory', lambda: slack_session_factory)

    keys.main(['create', '--label', 'demo', '--allow-writes', '--daily', '50'])
    created = capsys.readouterr().out
    key = re.search(KEY_SHAPE, created, re.MULTILINE).group(0)

    keys.main(['list'])
    listing = capsys.readouterr().out
    assert 'demo' in listing and 'daily=50' in listing and 'active' in listing
    assert key.split('.')[1] not in listing

    keys.main(['revoke', '--label', 'demo'])
    assert 'Revoked' in capsys.readouterr().out

    with slack_session_factory() as session:
        assert authenticate(session, key) is None
        assert [row.label for row in list_keys(session)] == ['demo']

def test_the_cli_rejects_a_duplicate_label(slack_session_factory, monkeypatch):
    monkeypatch.setattr('agentic_suite.db.get_session_factory', lambda: slack_session_factory)

    keys.main(['create', '--label', 'demo'])
    with pytest.raises(SystemExit):
        keys.main(['create', '--label', 'demo'])