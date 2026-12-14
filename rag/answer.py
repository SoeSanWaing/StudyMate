"""Compose a grounded, cited answer from retrieved slide passages.

The LLM is instructed to answer ONLY from the provided slide context and to
cite the passages it used by their [n] markers. If the context doesn't contain
the answer, it must say so rather than inventing one — this is the guard that
keeps a study tool trustworthy.

If no NVIDIA client is available, a rule-based fallback returns the top passages
verbatim with their citations, so the app still gives a grounded (if unpolished)
response offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from rag.retriever import Passage, format_context, retrieve

_SYSTEM = (
    "You are StudyMate, a study assistant for students. Answer the question "
    "USING ONLY the provided slide excerpts. Rules:\n"
    "- If the excerpts do not contain the answer, say: 'This isn't covered in "
    "the provided slides.' Do not use outside knowledge or invent facts.\n"
    "- Excerpts may come from DIFFERENT course modules or files. Use ONLY the "
    "excerpts that are actually relevant to the question's subject, and do NOT "
    "merge facts from unrelated modules. If excerpts disagree or describe "
    "different modules, prefer the ones matching the question and ignore the "
    "rest — never blend two modules' details into one answer.\n"
    "- Be clear and concise, suitable for a student revising.\n"
    "- Cite the excerpts you used with their bracket numbers, e.g. [1], [2].\n"
    "- Prefer the students' own slide wording where helpful."
)


_CITE_MARKER_RE = re.compile(r"\[(\d+)\]")


@dataclass
class RAGAnswer:
    """A grounded answer plus the passages/citations behind it."""

    answer: str
    passages: List[Passage] = field(default_factory=list)
    used_fallback: bool = False

    def all_citations(self) -> List[str]:
        """Every retrieved passage's citation (the full candidate list)."""
        return [p.citation() for p in self.passages]

    def cited_ranks(self) -> List[int]:
        """The [n] markers the answer actually referenced, in order, de-duped."""
        seen = []
        for m in _CITE_MARKER_RE.findall(self.answer or ""):
            r = int(m)
            if r not in seen:
                seen.append(r)
        return seen

    def used_passages(self, fallback_top: int = 2) -> List[Passage]:
        """Only the passages the answer actually cited (Perplexity-style).

        If the answer has no [n] markers (some models answer without citing),
        we do NOT dump every retrieved passage — we show just the top
        ``fallback_top`` by retrieval rank, which are the most relevant. This
        avoids the "showing everything" problem when the question really only
        touches one or two slides.
        """
        ranks = self.cited_ranks()
        if not ranks:
            ordered = sorted(self.passages, key=lambda p: p.rank)
            return ordered[:fallback_top]
        by_rank = {p.rank: p for p in self.passages}
        used = [by_rank[r] for r in ranks if r in by_rank]
        if used:
            return used
        ordered = sorted(self.passages, key=lambda p: p.rank)
        return ordered[:fallback_top]

    def citations(self) -> List[str]:
        """Citations to DISPLAY: only the ones the answer used."""
        return [p.citation() for p in self.used_passages()]


def _fallback_answer(question: str, passages: List[Passage]) -> RAGAnswer:
    if not passages:
        return RAGAnswer(
            answer="This isn't covered in the provided slides.",
            passages=[], used_fallback=True,
        )
    lines = [
        "(Offline mode — showing the most relevant slide excerpts.)",
        "",
    ]
    for p in passages:
        snippet = p.text.strip().replace("\n", " ")
        if len(snippet) > 300:
            snippet = snippet[:300] + "…"
        lines.append(f"[{p.rank}] ({p.citation()}) {snippet}")
    return RAGAnswer(answer="\n".join(lines), passages=passages, used_fallback=True)


def answer_question(
    store,
    question: str,
    *,
    client=None,
    k: Optional[int] = None,
    sources: Optional[List[str]] = None,
) -> RAGAnswer:
    """Retrieve, then produce a grounded cited answer.

    Args:
        store: a VectorStore.
        question: the user's question.
        client: an NvidiaClient (optional). If None/unavailable, use fallback.
        k: number of passages to retrieve.
        sources: optional list of document filenames to restrict retrieval to.
    """
    passages = retrieve(store, question, k=k, sources=sources)

    if not passages:
        return RAGAnswer(
            answer="This isn't covered in the provided slides.",
            passages=[], used_fallback=client is None,
        )

    if client is None or not getattr(client, "available", lambda: False)():
        return _fallback_answer(question, passages)

    context = format_context(passages)
    user = (
        f"Slide excerpts:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the excerpts above, and cite with [n]."
    )
    try:
        text = client.chat(_SYSTEM, user)
    except Exception:
        return _fallback_answer(question, passages)

    return RAGAnswer(answer=text or "", passages=passages, used_fallback=False)
