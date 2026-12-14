"""Shared rate limiting for all NVIDIA NIM calls.

Two complementary techniques (both requested):

1. THROTTLE (proactive): a process-wide minimum interval between requests so we
   never exceed the free-tier limit (~40 requests/min). Every call waits until
   at least ``MIN_REQUEST_INTERVAL`` seconds have passed since the previous one.

2. BACKOFF (reactive): if a call still fails with HTTP 429 (rate limited) or a
   transient error, wait and retry with exponentially growing delays
   (2s, 4s, 8s, ...), up to ``MAX_RETRIES``.

Batching (embedding many chunks per request) is handled by the caller; this
module just governs the pace and recovery of individual requests.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, TypeVar

import config

logger = logging.getLogger("studymate")

T = TypeVar("T")

# Process-wide throttle state (thread-safe): timestamp of the last request.
_lock = threading.Lock()
_last_request_ts = 0.0


def throttle() -> None:
    """Block until it's safe to make another request (min-interval spacing)."""
    global _last_request_ts
    with _lock:
        now = time.monotonic()
        wait = config.MIN_REQUEST_INTERVAL - (now - _last_request_ts)
        if wait > 0:
            time.sleep(wait)
        _last_request_ts = time.monotonic()


def _is_rate_limit_error(exc: Exception) -> bool:
    """Heuristic: does this exception look like a 429 / rate-limit?"""
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status == 429:
        return True
    text = str(exc).lower()
    return "429" in text or "rate limit" in text or "too many requests" in text


def call_with_limit(fn: Callable[[], T]) -> T:
    """Run ``fn`` under the throttle, retrying with backoff on 429/transient errors.

    Args:
        fn: a zero-argument callable that performs ONE NVIDIA request.

    Returns:
        Whatever ``fn`` returns.

    Raises:
        The last exception if all retries are exhausted.
    """
    last_exc: Exception | None = None
    for attempt in range(config.MAX_RETRIES + 1):
        throttle()
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - we re-raise after retries
            last_exc = exc
            if attempt >= config.MAX_RETRIES or not _is_rate_limit_error(exc):
                # Non-retryable, or out of attempts.
                if _is_rate_limit_error(exc):
                    logger.warning("Rate limit persisted after %d retries", attempt)
                raise
            delay = config.BACKOFF_BASE_SECONDS * (2 ** attempt)
            logger.info("Rate limited; backing off %.1fs (attempt %d)", delay, attempt + 1)
            time.sleep(delay)
    # Unreachable, but keeps type checkers happy.
    assert last_exc is not None
    raise last_exc
