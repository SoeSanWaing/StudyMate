"""Retrieval helpers: turn a question into ranked slide passages.

Thin layer over ``VectorStore.query`` that also formats the retrieved passages
into a numbered context block the LLM can read, and a parallel list of
citations the UI can display. Keeping these together guarantees the answer and
its citations refer to the same passages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import config


@dataclass
class Passage:
    """One retrieved slide passage with its citation fields."""

    rank: int            # 1-based position in the results
    text: str
    source_file: str
    page: int
    distance: float

    def citation(self) -> str:
        return f"{self.source_file} p.{self.page}"


def retrieve(store, question: str, k: Optional[int] = None,
             sources: Optional[List[str]] = None) -> List[Passage]:
    """Return ranked Passages for a question (empty list if nothing indexed).

    ``sources`` optionally scopes retrieval to specific document filenames.
    """
    k = config.TOP_K if k is None else k
    raw = store.query(question, k=k, sources=sources)
    passages: List[Passage] = []
    for i, r in enumerate(raw, start=1):
        passages.append(
            Passage(
                rank=i,
                text=r.get("text", ""),
                source_file=str(r.get("source_file", "?")),
                page=r.get("page", "?"),
                distance=float(r.get("distance", 0.0)),
            )
        )
    return passages


def format_context(passages: List[Passage]) -> str:
    """Build a numbered context block for the prompt, each tagged with its source."""
    blocks = []
    for p in passages:
        blocks.append(f"[{p.rank}] ({p.citation()})\n{p.text}")
    return "\n\n".join(blocks)
