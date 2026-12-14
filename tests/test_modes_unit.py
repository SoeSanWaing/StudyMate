"""Tests for mode detection and friendly error messages."""

from modes import ModeStatus, detect_modes, friendly_error


class FakeClient:
    def __init__(self, avail, reason="NVIDIA_API_KEY not set"):
        self._avail = avail
        self._reason = reason

    def available(self):
        return self._avail

    def reason_unavailable(self):
        return self._reason


class FakeStore:
    def __init__(self, n):
        self._n = n

    def count(self):
        return self._n


def test_detect_modes_online_with_index():
    m = detect_modes(FakeClient(True), FakeStore(250))
    assert m.llm_available is True
    assert m.index_ready is True
    assert m.index_chunks == 250
    assert "NVIDIA NIM online" in m.summary


def test_detect_modes_offline_empty_index():
    m = detect_modes(FakeClient(False), FakeStore(0))
    assert m.llm_available is False
    assert m.index_ready is False
    assert "Offline mode" in m.summary


def test_detect_modes_handles_store_error():
    class BadStore:
        def count(self):
            raise RuntimeError("boom")

    m = detect_modes(FakeClient(True), BadStore())
    assert m.index_chunks == 0
    assert m.index_ready is False


def test_friendly_error_rate_limit():
    assert "rate-limit" in friendly_error(RuntimeError("Error 429 Too Many Requests")).lower()


def test_friendly_error_timeout():
    assert "too long" in friendly_error(TimeoutError("request timed out")).lower()


def test_friendly_error_auth():
    assert "api key" in friendly_error(RuntimeError("401 unauthorized: bad api key")).lower()


def test_friendly_error_retired_model():
    assert "retired" in friendly_error(RuntimeError("410 model end of life")).lower()


def test_friendly_error_generic():
    assert "went wrong" in friendly_error(ValueError("weird")).lower()


def test_mode_status_is_frozen_dataclass():
    m = ModeStatus(llm_available=True, llm_reason="", index_chunks=1,
                   index_ready=True, vision_configured=True)
    import pytest

    with pytest.raises(Exception):
        m.index_chunks = 5  # frozen
