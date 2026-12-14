"""Tests for the handwritten-notes vision feature (mocked, offline)."""

import io

from vision.notes import check_notes, downscale_image, transcribe_notes


def _make_png(w=2000, h=1500) -> bytes:
    """Create a large test PNG so downscale has something to shrink."""
    from PIL import Image

    img = Image.new("RGB", (w, h), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeStore:
    def __init__(self, rows):
        self._rows = rows

    def query(self, text, k=None, sources=None):
        return self._rows[: (k or len(self._rows))]


class FakeClient:
    def __init__(self, vision_reply="# Notes\n- Decision trees split data",
                 chat_reply="**Correct** You noted splitting [1]."):
        self.vision_reply = vision_reply
        self.chat_reply = chat_reply
        self.available_flag = True

    def available(self):
        return self.available_flag

    def vision(self, prompt, image_bytes, mime="image/png", max_tokens=None):
        return self.vision_reply

    def chat(self, system, user, model=None, temperature=None, max_tokens=None):
        return self.chat_reply


ROWS = [
    {"text": "Decision trees split data by feature thresholds.",
     "source_file": "Decision_Trees.pdf", "page": 4, "distance": 0.4},
]


def test_downscale_shrinks_large_image():
    big = _make_png(2000, 1500)
    data, mime = downscale_image(big, max_px=512)
    from PIL import Image

    img = Image.open(io.BytesIO(data))
    assert max(img.size) <= 512
    assert mime == "image/png"


def test_downscale_keeps_small_image():
    small = _make_png(100, 80)
    data, mime = downscale_image(small, max_px=512)
    from PIL import Image

    img = Image.open(io.BytesIO(data))
    assert max(img.size) <= 512


def test_transcribe_returns_markdown():
    out = transcribe_notes(_make_png(300, 200), client=FakeClient())
    assert out["used_fallback"] is False
    assert "Decision trees" in out["text"]


def test_transcribe_without_client():
    out = transcribe_notes(_make_png(300, 200), client=None)
    assert out["used_fallback"] is True
    assert out["text"] == ""


def test_check_notes_full_flow():
    out = check_notes(_make_png(300, 200), store=FakeStore(ROWS), client=FakeClient())
    assert out["used_fallback"] is False
    assert "Decision trees" in out["transcription"]
    assert "**Correct**" in out["review"]
    assert out["citations"] == ["Decision_Trees.pdf p.4"]


def test_check_notes_transcription_fails():
    client = FakeClient()
    client.available_flag = False
    out = check_notes(_make_png(300, 200), store=FakeStore(ROWS), client=client)
    assert out["used_fallback"] is True
    assert out["transcription"] == ""


def test_check_notes_without_store_transcribes_only():
    out = check_notes(_make_png(300, 200), store=None, client=FakeClient())
    # Transcribed, but no slides to compare -> fallback review, text present.
    assert out["transcription"] != ""
    assert out["used_fallback"] is True
