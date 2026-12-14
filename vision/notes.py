"""Handwritten-notes feature (multimodal / vision).

A student uploads a photo of their handwritten notes or an answer. Two actions:

1. TRANSCRIBE  — convert the handwriting to clean digital text (Markdown).
2. CHECK       — transcribe, then compare the content against the course slides
                 (via RAG) and tell the student what's correct, what's missing,
                 and what's wrong — grounded in the slides with citations.

Images are downscaled (Pillow) before upload to keep requests small/fast and
within the rate limit. All model calls go through ``NvidiaClient`` (vision for
reading the image, chat for the slide comparison), which is rate-limited.
"""

from __future__ import annotations

import io
import logging
from typing import Optional

import config

logger = logging.getLogger("studymate")

_TRANSCRIBE_PROMPT = (
    "You are an OCR and note-digitizing assistant. Read the handwriting in this "
    "image and transcribe it into clean, well-structured Markdown. Preserve "
    "headings, bullet points, equations, and lists. If something is illegible, "
    "write [illegible]. Output ONLY the transcribed notes, no commentary."
)

_CHECK_SYSTEM = (
    "You are StudyMate, checking a student's notes against their course slides. "
    "You are given the student's transcribed notes and relevant slide excerpts. "
    "Produce a short, encouraging review with three sections:\n"
    "**Correct** — points the notes got right.\n"
    "**Missing** — important points from the slides the notes omitted.\n"
    "**Check again** — anything in the notes that looks wrong or unclear.\n"
    "Base every judgement ONLY on the slide excerpts and cite them with [n]. "
    "If the notes are off-topic for the slides, say so."
)


def downscale_image(image_bytes: bytes, max_px: Optional[int] = None) -> tuple[bytes, str]:
    """Resize an image so its longest side <= max_px; return (bytes, mime).

    Falls back to the original bytes if Pillow can't process it.
    """
    max_px = config.MAX_IMAGE_PX if max_px is None else max_px
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes))
        img = img.convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_px:
            scale = max_px / float(longest)
            img = img.resize((int(w * scale), int(h * scale)))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), "image/png"
    except Exception as e:  # pragma: no cover - defensive
        logger.warning("Image downscale failed (%s); using original", e)
        return image_bytes, "image/png"


def transcribe_notes(image_bytes: bytes, *, client=None) -> dict:
    """Transcribe handwriting to Markdown. Returns {'text', 'used_fallback'}."""
    if client is None or not getattr(client, "available", lambda: False)():
        return {"text": "", "used_fallback": True,
                "note": "Transcription needs a vision-capable NVIDIA model."}
    data, mime = downscale_image(image_bytes)
    try:
        text = client.vision(_TRANSCRIBE_PROMPT, data, mime=mime)
    except Exception as e:
        logger.warning("Vision transcription failed: %s", e)
        return {"text": "", "used_fallback": True,
                "note": "Could not read the image right now."}
    return {"text": text or "", "used_fallback": False}


def check_notes(image_bytes: bytes, *, store=None, client=None, k: Optional[int] = None) -> dict:
    """Transcribe, then check the notes against the slides.

    Returns {'transcription', 'review', 'citations', 'used_fallback'}.
    """
    t = transcribe_notes(image_bytes, client=client)
    transcription = t["text"]
    if t["used_fallback"] or not transcription:
        return {"transcription": transcription, "review": "",
                "citations": [], "used_fallback": True,
                "note": t.get("note", "")}

    # Retrieve slide context relevant to what the student wrote.
    citations: list[str] = []
    context = ""
    if store is not None:
        from rag.retriever import format_context, retrieve

        passages = retrieve(store, transcription[:800], k=k)
        citations = [p.citation() for p in passages]
        context = format_context(passages)

    if client is None or not getattr(client, "available", lambda: False)() or not context:
        # Transcription succeeded but we can't compare without slides/model.
        return {"transcription": transcription, "review": "",
                "citations": citations, "used_fallback": True,
                "note": "Transcribed, but slide comparison is unavailable."}

    user = (
        f"Student's transcribed notes:\n{transcription}\n\n"
        f"Relevant slide excerpts:\n{context}\n\n"
        "Write the review now."
    )
    try:
        review = client.chat(_CHECK_SYSTEM, user, max_tokens=900)
    except Exception:
        review = ""
    return {"transcription": transcription, "review": review or "",
            "citations": citations, "used_fallback": review == ""}
