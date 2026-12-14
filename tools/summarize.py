"""Summarize a topic from retrieved slide passages (seq2seq generation).

This is a sequence-to-sequence task in the RAD-course sense: input sequence
(the slide excerpts) -> a new, condensed output sequence (the summary). The
summary is grounded in the slides and cites them.
"""

from __future__ import annotations

from typing import Optional

from rag.retriever import format_context, retrieve

_SYSTEM = (
    "You are StudyMate. Write a concise, well-structured revision summary of the "
    "topic USING ONLY the provided slide excerpts. Use short bullet points "
    "grouped under clear headings. Cite excerpts with [n]. If the excerpts do "
    "not cover the topic, say so briefly instead of inventing content."
)


def summarize_topic(store, topic: str, *, client=None, k: Optional[int] = None,
                    sources: Optional[list] = None) -> dict:
    """Return {'summary': str, 'citations': [str], 'used_fallback': bool}."""
    passages = retrieve(store, topic, k=k, sources=sources)
    citations = [p.citation() for p in passages]

    if not passages:
        return {"summary": "This topic isn't covered in the provided slides.",
                "citations": [], "used_fallback": client is None}

    if client is None or not getattr(client, "available", lambda: False)():
        # Offline fallback: stitch the excerpts into a simple bulleted digest.
        bullets = []
        for p in passages:
            snip = p.text.strip().replace("\n", " ")
            bullets.append(f"- ({p.citation()}) {snip[:200]}")
        return {"summary": "Key points from the slides:\n" + "\n".join(bullets),
                "citations": citations, "used_fallback": True}

    context = format_context(passages)
    user = f"Topic: {topic}\n\nSlide excerpts:\n{context}\n\nWrite the summary now."
    try:
        text = client.chat(_SYSTEM, user)
    except Exception:
        return {"summary": "Could not generate a summary right now.",
                "citations": citations, "used_fallback": True}
    return {"summary": text or "", "citations": citations, "used_fallback": False}
