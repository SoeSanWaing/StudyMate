"""Tests for the throttle + backoff rate limiter."""

import time

import config
import rate_limit


def test_throttle_spaces_requests(monkeypatch):
    # Force a known interval and reset state.
    monkeypatch.setattr(config, "MIN_REQUEST_INTERVAL", 0.2, raising=False)
    rate_limit._last_request_ts = 0.0

    t0 = time.monotonic()
    rate_limit.throttle()  # first call: no wait (last_ts was 0 long ago)
    rate_limit.throttle()  # second call: must wait ~0.2s
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.18  # allow a little timing slack


def test_call_with_limit_returns_value():
    assert rate_limit.call_with_limit(lambda: 42) == 42


def test_backoff_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(config, "MAX_RETRIES", 3, raising=False)
    monkeypatch.setattr(config, "BACKOFF_BASE_SECONDS", 0.0, raising=False)  # no real sleep
    monkeypatch.setattr(config, "MIN_REQUEST_INTERVAL", 0.0, raising=False)

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429 Too Many Requests")
        return "ok"

    assert rate_limit.call_with_limit(flaky) == "ok"
    assert calls["n"] == 3


def test_non_rate_limit_error_not_retried(monkeypatch):
    monkeypatch.setattr(config, "MAX_RETRIES", 3, raising=False)
    monkeypatch.setattr(config, "MIN_REQUEST_INTERVAL", 0.0, raising=False)

    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise ValueError("bad input")  # not a 429

    import pytest

    with pytest.raises(ValueError):
        rate_limit.call_with_limit(boom)
    assert calls["n"] == 1  # tried once, not retried


def test_rate_limit_error_exhausts_retries(monkeypatch):
    monkeypatch.setattr(config, "MAX_RETRIES", 2, raising=False)
    monkeypatch.setattr(config, "BACKOFF_BASE_SECONDS", 0.0, raising=False)
    monkeypatch.setattr(config, "MIN_REQUEST_INTERVAL", 0.0, raising=False)

    calls = {"n": 0}

    def always_limited():
        calls["n"] += 1
        raise RuntimeError("rate limit exceeded")

    import pytest

    with pytest.raises(RuntimeError):
        rate_limit.call_with_limit(always_limited)
    assert calls["n"] == 3  # initial + 2 retries
