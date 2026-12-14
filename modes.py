"""Runtime mode detection + friendly error messages (single source of truth).

The UI reads ``detect_modes`` to show an honest status banner: whether the
NVIDIA models are reachable, whether the slide index is present, and whether a
vision model is configured. ``friendly_error`` turns raw exceptions (429s,
timeouts, auth) into short, student-friendly notices.
"""

from __future__ import annotations

from dataclasses import dataclass

import config


@dataclass(frozen=True)
class ModeStatus:
    """What's available right now, for the status banner."""

    llm_available: bool
    llm_reason: str
    index_chunks: int
    index_ready: bool
    vision_configured: bool

    @property
    def summary(self) -> str:
        parts = []
        parts.append("NVIDIA NIM online" if self.llm_available
                     else f"Offline mode ({self.llm_reason})")
        parts.append(f"{self.index_chunks} slide chunks"
                     if self.index_ready else "index empty")
        return " · ".join(parts)


def detect_modes(client, store) -> ModeStatus:
    """Build a ModeStatus from the live client + store."""
    available = bool(getattr(client, "available", lambda: False)())
    reason = "" if available else getattr(client, "reason_unavailable", lambda: "unavailable")()
    try:
        n = store.count()
    except Exception:
        n = 0
    return ModeStatus(
        llm_available=available,
        llm_reason=reason,
        index_chunks=n,
        index_ready=n > 0,
        vision_configured=bool(config.VISION_MODEL),
    )


def friendly_error(exc: Exception) -> str:
    """Turn an exception into a short, student-friendly message."""
    text = str(exc).lower()
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status == 429 or "rate limit" in text or "too many requests" in text or "429" in text:
        return ("The free NVIDIA tier is rate-limited (40 requests/minute). "
                "Please wait a few seconds and try again.")
    if "timed out" in text or "timeout" in text:
        return "The model took too long to respond. Please try again."
    if status in (401, 403) or "api key" in text or "unauthorized" in text:
        return "The NVIDIA API key is missing or invalid. Check your .env / Secrets."
    if status == 410 or "end of life" in text or "410" in text:
        return ("The selected model has been retired. Update the model name in "
                "your .env / Secrets to a currently available one.")
    return "Something went wrong talking to the model. Please try again."
