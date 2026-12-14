"""Build and query a persisted Chroma vector index of slide chunks.

The embedder is injected (a ``NvidiaClient``-like object with ``.embed(texts,
input_type=...)``), so tests can pass a fake and real runs pass the NVIDIA
client. Embeddings are produced in batches and the whole index is persisted to
disk (``config.CHROMA_DIR``), so we embed ONCE and reload instantly afterwards
(Option A: a prebuilt index is committed for deployment).
"""

from __future__ import annotations

import logging
from typing import List, Optional, Protocol

import config
from ingest.chunker import Chunk, chunk_pages
from ingest.loader import load_dir

logger = logging.getLogger("studymate")


class Embedder(Protocol):
    """Anything that can embed a batch of texts (NvidiaClient satisfies this)."""

    def embed(self, texts: List[str], *, input_type: str = "passage") -> List[List[float]]:
        ...


def _batched(items: List, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


class VectorStore:
    """Thin wrapper over a persisted Chroma collection."""

    def __init__(self, embedder: Embedder, persist_dir: Optional[str] = None,
                 collection: Optional[str] = None) -> None:
        import chromadb

        self.embedder = embedder
        self.persist_dir = persist_dir or str(config.CHROMA_DIR)
        self.collection_name = collection or config.COLLECTION_NAME
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        # We compute embeddings ourselves (via NVIDIA), so no Chroma embedding fn.
        self._col = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    # -- state ---------------------------------------------------------------
    def count(self) -> int:
        return self._col.count()

    def is_built(self) -> bool:
        return self.count() > 0

    def list_sources(self) -> List[str]:
        """Return the distinct source filenames currently in the index.

        Includes both the built-in decks and any user uploads, so the UI can
        show the true library (not just what's in the data/slides folder).
        """
        try:
            got = self._col.get(include=["metadatas"])
        except Exception:
            return []
        names = set()
        for meta in (got.get("metadatas") or []):
            if meta and meta.get("source_file"):
                names.add(str(meta["source_file"]))
        return sorted(names)

    def delete_source(self, source_file: str) -> int:
        """Remove every chunk belonging to ``source_file``. Returns #deleted.

        Used by the library's "delete document" action. Matches on the
        ``source_file`` metadata so it removes both built-in and uploaded docs.
        """
        try:
            got = self._col.get(where={"source_file": source_file}, include=[])
            ids = got.get("ids", []) or []
        except Exception:
            ids = []
        if not ids:
            return 0
        self._col.delete(ids=ids)
        return len(ids)

    # -- building ------------------------------------------------------------
    def add_chunks(self, chunks: List[Chunk]) -> int:
        """Embed and add chunks (skipping ids already present). Returns #added."""
        if not chunks:
            return 0

        # Skip chunks whose ids are already in the collection (idempotent adds).
        existing = set()
        try:
            got = self._col.get(ids=[c.id for c in chunks])
            existing = set(got.get("ids", []) or [])
        except Exception:
            existing = set()
        new_chunks = [c for c in chunks if c.id not in existing]
        if not new_chunks:
            logger.info("No new chunks to add (all %d already indexed)", len(chunks))
            return 0

        added = 0
        for batch in _batched(new_chunks, config.EMBED_BATCH_SIZE):
            vectors = self.embedder.embed([c.text for c in batch], input_type="passage")
            self._col.add(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=vectors,
                metadatas=[c.metadata() for c in batch],
            )
            added += len(batch)
            logger.info("Indexed %d/%d chunks", added, len(new_chunks))
        return added

    def build_from_dir(self, directory: Optional[str] = None, *, force: bool = False) -> int:
        """Load PDFs from a directory and index them. Skips if already built.

        Returns the number of chunks added (0 if it was already built and not
        forced).
        """
        if self.is_built() and not force:
            logger.info("Index already built (%d chunks); skipping", self.count())
            return 0
        pages = load_dir(directory or config.DATA_DIR)
        chunks = chunk_pages(pages)
        return self.add_chunks(chunks)

    def add_uploaded(self, pages, *, id_prefix: str = "upload") -> int:
        """Index user-uploaded pages live (namespaced ids)."""
        chunks = chunk_pages(pages, id_prefix=id_prefix)
        return self.add_chunks(chunks)

    # -- querying ------------------------------------------------------------
    def query(self, text: str, k: Optional[int] = None,
              sources: Optional[List[str]] = None) -> List[dict]:
        """Return top-k matches as dicts: {text, source_file, page, distance}.

        Args:
            sources: if given, restrict the search to these ``source_file``
                names (metadata filter). This scopes answers to the document(s)
                the user selected, so a question about one module can't pull in
                similar-looking chunks from another.
        """
        k = config.TOP_K if k is None else k
        if self.count() == 0:
            return []
        where = None
        if sources:
            where = ({"source_file": sources[0]} if len(sources) == 1
                     else {"source_file": {"$in": list(sources)}})
        qvec = self.embedder.embed([text], input_type="query")[0]
        res = self._col.query(
            query_embeddings=[qvec],
            n_results=min(k, self.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        out: List[dict] = []
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            out.append({
                "text": doc,
                "source_file": (meta or {}).get("source_file", "?"),
                "page": (meta or {}).get("page", "?"),
                "distance": dist,
            })
        return out
