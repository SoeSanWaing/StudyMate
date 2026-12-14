"""Load PDFs into per-page text, preserving the source file and page number.

Each page becomes a ``PageText`` carrying enough metadata to cite later
("which deck, which page"). Page numbers are 1-based to match what a human
sees in a slide viewer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

logger = logging.getLogger("studymate")


@dataclass
class PageText:
    """Text extracted from one PDF page."""

    source_file: str   # e.g. "C387_L09_Decision_Trees.pdf"
    page: int          # 1-based page number
    text: str


def _clean(text: str) -> str:
    """Normalize whitespace from a PDF text extraction."""
    # Collapse runs of blank lines and trailing spaces; keep single newlines.
    lines = [ln.rstrip() for ln in (text or "").splitlines()]
    out: List[str] = []
    blank = False
    for ln in lines:
        if ln.strip() == "":
            if not blank:
                out.append("")
            blank = True
        else:
            out.append(ln)
            blank = False
    return "\n".join(out).strip()


def load_pdf(path: str | Path) -> List[PageText]:
    """Extract text from a single PDF, one ``PageText`` per non-empty page."""
    from pypdf import PdfReader

    path = Path(path)
    reader = PdfReader(str(path))
    pages: List[PageText] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as e:  # pragma: no cover - defensive per-page
            logger.warning("Failed to extract %s page %d: %s", path.name, i, e)
            raw = ""
        text = _clean(raw)
        if text:
            pages.append(PageText(source_file=path.name, page=i, text=text))
    logger.info("Loaded %s: %d pages with text", path.name, len(pages))
    return pages


def load_dir(directory: str | Path) -> List[PageText]:
    """Load every PDF in a directory (sorted by filename)."""
    directory = Path(directory)
    pages: List[PageText] = []
    if not directory.is_dir():
        logger.warning("Slides directory not found: %s", directory)
        return pages
    for pdf in sorted(directory.glob("*.pdf")):
        pages.extend(load_pdf(pdf))
    return pages
