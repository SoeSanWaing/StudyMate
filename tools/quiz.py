"""Generate quiz questions from retrieved slide passages (seq2seq generation).

Produces N multiple-choice questions grounded in the slides, each with 4
options, the correct answer, a short explanation, and a citation. Output is
parsed into structured ``QuizQuestion`` objects so the UI can render
interactive cards.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Optional

from rag.retriever import format_context, retrieve

_SYSTEM = (
    "You are StudyMate, a quiz generator. Using ONLY the provided slide "
    "excerpts, write multiple-choice questions to help a student revise. "
    "Return STRICT JSON: a list of objects with keys "
    '"question", "options" (array of 4 strings), "answer_index" (0-3), '
    '"explanation" (one sentence), "citation" (e.g. "Deck.pdf p.5"). '
    "Base every question and answer on the excerpts; do not invent facts. "
    "Return ONLY the JSON array, no prose."
)


@dataclass
class QuizQuestion:
    question: str
    options: List[str]
    answer_index: int
    explanation: str
    citation: str


def _parse_quiz(text: str) -> List[QuizQuestion]:
    """Extract the JSON array from the model output and validate each item."""
    if not text:
        return []
    # Grab the first [...] block to tolerate stray prose.
    m = re.search(r"\[.*\]", text, re.DOTALL)
    raw = m.group(0) if m else text
    try:
        data = json.loads(raw)
    except Exception:
        return []
    out: List[QuizQuestion] = []
    for item in data if isinstance(data, list) else []:
        try:
            opts = [str(o) for o in item["options"]][:4]
            if len(opts) != 4:
                continue
            idx = int(item.get("answer_index", 0))
            idx = max(0, min(3, idx))
            out.append(QuizQuestion(
                question=str(item["question"]).strip(),
                options=opts,
                answer_index=idx,
                explanation=str(item.get("explanation", "")).strip(),
                citation=str(item.get("citation", "")).strip(),
            ))
        except Exception:
            continue
    return out


def generate_quiz(store, topic: str, *, n: int = 5, client=None,
                  k: Optional[int] = None, sources: Optional[list] = None) -> dict:
    """Return {'questions': [QuizQuestion], 'citations': [str], 'used_fallback': bool}."""
    passages = retrieve(store, topic, k=k, sources=sources)
    citations = [p.citation() for p in passages]

    if not passages or client is None or not getattr(client, "available", lambda: False)():
        return {"questions": [], "citations": citations,
                "used_fallback": True,
                "note": "Quiz generation needs the slides and an available model."}

    context = format_context(passages)
    user = (
        f"Topic: {topic}\nNumber of questions: {n}\n\n"
        f"Slide excerpts:\n{context}\n\nReturn the JSON array now."
    )
    try:
        text = client.chat(_SYSTEM, user, max_tokens=1200)
    except Exception:
        return {"questions": [], "citations": citations, "used_fallback": True}

    questions = _parse_quiz(text)[:n]
    return {"questions": questions, "citations": citations,
            "used_fallback": False}
