"""Split page texts into overlapping chunks, each carrying its citation.

A chunk is the unit we embed and retrieve. Keeping ``source_file`` + ``page``
on every chunk is what lets the RAG answer cite exactly where a fact came from
(e.g. "Decision Trees, p.7").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import config
from ingest.loader import PageText


@dataclass
class Chunk:
    """One retrievable chunk of slide text with a stable id + citation."""

    id: str
    text: str
    source_file: str
    page: int

    def citation(self) -> str:
        """Human-readable citation, e.g. 'C387_L09_Decision_Trees.pdf p.7'."""
        return f"{self.source_file} p.{self.page}"

    def metadata(self) -> dict:
        return {"source_file": self.source_file, "page": self.page}


def _split_text(text: str, size: int, overlap: int) -> List[str]:
    """Character-based splitter with overlap, preferring to break on whitespace."""
    if size <= 0:
        return [text]
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        # Try to end on a whitespace boundary (nicer chunks), but don't go too far back.
        if end < n:
            window = text.rfind(" ", start + int(size * 0.6), end)
            if window != -1:
                end = window
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pages(
    pages: List[PageText],
    *,
    size: int | None = None,
    overlap: int | None = None,
    id_prefix: str = "",
) -> List[Chunk]:
    """Turn page texts into Chunks with ids and citations.

    Args:
        pages: output of the loader.
        size/overlap: chunk sizing (defaults from config).
        id_prefix: optional prefix to namespace chunk ids (e.g. "upload").
    """
    size = config.CHUNK_SIZE if size is None else size
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap

    chunks: List[Chunk] = []
    for p in pages:
        for j, piece in enumerate(_split_text(p.text, size, overlap)):
            base = f"{p.source_file}:{p.page}:{j}"
            cid = f"{id_prefix}:{base}" if id_prefix else base
            chunks.append(
                Chunk(id=cid, text=piece, source_file=p.source_file, page=p.page)
            )
    return chunks
