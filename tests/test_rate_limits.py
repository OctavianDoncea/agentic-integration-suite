from __future__ import annotations
import pytest
from datetime import datetime, timedelta, timezone
from agentic_suite.agents.auth import AuthenticatedKey
from agentic_suite.agents.limits import RateLimitExceeded, SlidingWindowLimiter, enforce_limits
from agentic_suite.agents.loop import RunTrace
from agentic_suite.agents.run_store import new_run_id, persist_run

NOW = datetime(2026, 11, 4, 15, 30, tzinfo=timezone.utc)

class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

def make_key(**overrides) -> AuthenticatedKey:
    base = {
        'id': 'k1',
        'label': 'demo',
        'allow_writes': False,
        'is_admin': False,
        'team_id': None,
        'rate_limit_per_minute': 5,
        'daily_run_limit': 3,
    }
    return AuthenticatedKey(**{**base, **overrides})

def record_run(session, key_id: str, when: datetime) -> None:
    persist_run(
        session,
        run_id=new_run_id(),
        prompt='x',
        trace=RunTrace(),
        status='completed',
        model='m',
        provider=None,
        final_text=None,
        error_type=None,
        team_id=None,
        api_key_id=key_id,
        api_key_label='demo',
        allow_writes=False,
        write_tools=None,
        store_content=True,
        now=when,
    )

# Sliding window
def test_the_window_allows_up_to_the_limit_then_denies():
    limiter = SlidingWindowLimiter(clock=Clock())
    results = [limiter.check('k', 3) for _ in range(4)]

    assert [r.allowed for r in results] == [True, True, True, False]
    assert [r.remaining for r in results] == [2, 1, 0, 0]
    assert results[3].retry_after == pytest.approx(60.0)

def test_slots_free_up_as_the_oldest_hits_age_out():
    clock = Clock()
    limiter = SlidingWindowLimiter(clock=clock)
    for _ in range(3):
        limiter.check('k', 3)
        clock.now += 10

    denied = limiter.check('k', 3)  # t=30
    assert not denied.allowed
    assert denied.retry_after == pytest.approx(30.0)

    clock.now = 1000.0 + 60.0
    assert limiter.check('k', 3).allowed

def test_a_denied_request_does_not_extend_the_lockout():
    clock = Clock()
    limiter = SlidingWindowLimiter(clock=clock)
    for _ in range(2):
        limiter.check('k', 2)

    for _ in range(50):
        clock.now += 1
        assert not limiter.check('k', 2).allowed

    clock.now = 1000.0 + 60.0
    assert limiter.check('k', 2).allowed

def test_keys_are_independent():
    limiter = SlidingWindowLimiter(clock=Clock())
    limiter.check('a', 1)

    assert not limiter.check('a', 1).allowed
    assert limiter.check('b', 1).allowed

def test_a_changed_limit_takes_effect_immediately():
    limiter = SlidingWindowLimiter(clock=Clock())
    limiter.check('k', 5)
    limiter.check('k', 5)

    assert not limiter.check('k', 2).allowed
    assert limiter.check('k', 10).allowed

def test_enforcement_reports_what_is_left(slack_session):
    admitted = enforce_limits(slack_session, make_key(), SlidingWindowLimiter(clock=Clock()), now=NOW)

    assert (admitted.minute_limit, admitted.minute_remaining) == (5, 4)
    assert (admitted.daily_limit, admitted.daily_remaining) == (3, 2)

def test_the_minute_limit_raises_with_a_retry_after(slack_session):
    limiter = SlidingWindowLimiter(clock=Clock())
    key = make_key(rate_limit_per_minute=1)
    enforce_limits(slack_session, key, limiter, now=NOW)

    with pytest.raises(RateLimitExceeded) as caught:
        enforce_limits(slack_session, key, limiter, now=NOW)

    assert caught.value.scope == 'minute'
    assert caught.value.retry_after_seconds == 60
    assert caught.value.detail() == {'error': 'rate_limited', 'limit': 1, 'retry_after_seconds': 60}

def test_the_daily_cap_counts_only_todays_runs_by_this_key(slack_session):
    record_run(slack_session, 'k1', NOW.replace(hour=1))
    record_run(slack_session, 'k1', NOW.replace(hour=2))
    record_run(slack_session, 'k1', NOW - timedelta(days=1))  # yesterday
    record_run(slack_session, 'other', NOW.replace(hour=3))  # someone else

    admitted = enforce_limits(slack_session, make_key(), SlidingWindowLimiter(clock=Clock()), now=NOW)
    assert admitted.daily_remaining == 0  # 3 - 2 used - this one

def test_the_daily_cap_raises_with_the_time_to_midnight(slack_session):
    for hour in (1, 2, 3):
        record_run(slack_session, 'k1', NOW.replace(hour=hour))

    with pytest.raises(RateLimitExceeded) as caught:
        enforce_limits(slack_session, make_key(), SlidingWindowLimiter(clock=Clock()), now=NOW)

    assert caught.value.scope == 'day'
    assert caught.value.retry_after_seconds == 8 * 3600 + 30 * 60
    assert caught.value.detail()['error'] == 'daily_limit_reached'

def test_zero_means_unlimited(slack_session):
    limiter = SlidingWindowLimiter(clock=Clock())
    key = make_key(rate_limit_per_minute=0, daily_run_limit=0)

    for _ in range(100):
        admitted = enforce_limits(slack_session, key, limiter, now=NOW)

    assert admitted.minute_limit is None and admitted.daily_limit is None