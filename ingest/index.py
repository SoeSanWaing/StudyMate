"""Vector index of slide chunks, with two interchangeable backends.

- ``PineconeVectorStore``: a HOSTED, private index (Pinecone). Keeps the slide
  text out of the public GitHub repo — only someone with the API key can read
  it. This is the production/deploy backend.
- ``ChromaVectorStore``: a LOCAL, file-based index. Used for offline tests and
  development without a Pinecone account.

Both expose the same interface (``add_chunks``, ``build_from_dir``,
``add_uploaded``, ``query``, ``count``, ``is_built``, ``list_sources``,
``delete_source``) so the rest of the app doesn't care which is active.

The embedder is injected (a ``NvidiaClient``-like object with ``.embed(texts,
input_type=...)``), so tests can pass an offline fake.

Use ``make_vectorstore(embedder)`` to get the backend chosen by config, or
instantiate a class directly. ``VectorStore`` is an alias kept for existing
imports/tests (local Chroma).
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


# ===========================================================================
# Shared build/query logic (both backends inherit this)
# ===========================================================================
class _BaseVectorStore:
    """Common build helpers; subclasses implement the storage primitives."""

    embedder: Embedder

    # -- storage primitives (implemented by subclasses) ----------------------
    def count(self) -> int:
        raise NotImplementedError

    def _existing_ids(self, ids: List[str]) -> set:
        raise NotImplementedError

    def _upsert(self, ids, texts, vectors, metadatas) -> None:
        raise NotImplementedError

    # -- shared behavior -----------------------------------------------------
    def is_built(self) -> bool:
        return self.count() > 0

    def add_chunks(self, chunks: List[Chunk]) -> int:
        """Embed and add chunks (skipping ids already present). Returns #added."""
        if not chunks:
            return 0
        try:
            existing = self._existing_ids([c.id for c in chunks])
        except Exception:
            existing = set()
        new_chunks = [c for c in chunks if c.id not in existing]
        if not new_chunks:
            logger.info("No new chunks to add (all %d already indexed)", len(chunks))
            return 0

        added = 0
        for batch in _batched(new_chunks, config.EMBED_BATCH_SIZE):
            vectors = self.embedder.embed([c.text for c in batch], input_type="passage")
            self._upsert(
                ids=[c.id for c in batch],
                texts=[c.text for c in batch],
                vectors=vectors,
                metadatas=[{**c.metadata(), "text": c.text} for c in batch],
            )
            added += len(batch)
            logger.info("Indexed %d/%d chunks", added, len(new_chunks))
        return added

    def build_from_dir(self, directory: Optional[str] = None, *, force: bool = False) -> int:
        if self.is_built() and not force:
            logger.info("Index already built (%d chunks); skipping", self.count())
            return 0
        pages = load_dir(directory or config.DATA_DIR)
        chunks = chunk_pages(pages)
        return self.add_chunks(chunks)

    def add_uploaded(self, pages, *, id_prefix: str = "upload") -> int:
        chunks = chunk_pages(pages, id_prefix=id_prefix)
        return self.add_chunks(chunks)


# ===========================================================================
# Local Chroma backend (offline dev + tests)
# ===========================================================================
class ChromaVectorStore(_BaseVectorStore):
    def __init__(self, embedder: Embedder, persist_dir: Optional[str] = None,
                 collection: Optional[str] = None) -> None:
        import chromadb

        self.embedder = embedder
        self.persist_dir = persist_dir or str(config.CHROMA_DIR)
        self.collection_name = collection or config.COLLECTION_NAME
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._col = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self._col.count()

    def _existing_ids(self, ids: List[str]) -> set:
        got = self._col.get(ids=ids)
        return set(got.get("ids", []) or [])

    def _upsert(self, ids, texts, vectors, metadatas) -> None:
        self._col.add(ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas)

    def list_sources(self) -> List[str]:
        try:
            got = self._col.get(include=["metadatas"])
        except Exception:
            return []
        names = {str(m["source_file"]) for m in (got.get("metadatas") or [])
                 if m and m.get("source_file")}
        return sorted(names)

    def delete_source(self, source_file: str) -> int:
        try:
            got = self._col.get(where={"source_file": source_file}, include=[])
            ids = got.get("ids", []) or []
        except Exception:
            ids = []
        if not ids:
            return 0
        self._col.delete(ids=ids)
        return len(ids)

    def query(self, text: str, k: Optional[int] = None,
              sources: Optional[List[str]] = None) -> List[dict]:
        k = config.TOP_K if k is None else k
        if self.count() == 0:
            return []
        where = None
        if sources:
            where = ({"source_file": sources[0]} if len(sources) == 1
                     else {"source_file": {"$in": list(sources)}})
        qvec = self.embedder.embed([text], input_type="query")[0]
        res = self._col.query(
            query_embeddings=[qvec], n_results=min(k, self.count()),
            where=where, include=["documents", "metadatas", "distances"],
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


# ===========================================================================
# Hosted Pinecone backend — INTEGRATED EMBEDDING (private; content stays off
# the public repo). Pinecone embeds the text server-side with its hosted model
# (e.g. llama-text-embed-v2), so we send and search with TEXT, not vectors.
# The embedder argument is unused for RAG here (kept for a uniform interface);
# NVIDIA is still used elsewhere for chat / translation / vision.
# ===========================================================================
class PineconeVectorStore(_BaseVectorStore):
    # The record field that holds the text Pinecone embeds. Must match the
    # index's embed field_map (your index uses "chunk_text").
    TEXT_FIELD = "chunk_text"

    def __init__(self, embedder: Embedder, index_name: Optional[str] = None) -> None:
        from pinecone import Pinecone

        self.embedder = embedder  # unused for retrieval on an integrated index
        self.index_name = index_name or config.PINECONE_INDEX
        self.namespace = config.PINECONE_NAMESPACE
        self._pc = Pinecone(api_key=config.PINECONE_API_KEY)
        self._index = self._pc.Index(self.index_name)

    def count(self) -> int:
        try:
            stats = self._index.describe_index_stats()
            # Prefer the namespace count when available.
            ns = (stats.get("namespaces") or {}).get(self.namespace)
            if ns and "vector_count" in ns:
                return int(ns["vector_count"])
            return int(stats.get("total_vector_count", 0) or 0)
        except Exception:
            return 0

    def _existing_ids(self, ids: List[str]) -> set:
        try:
            fetched = self._index.documents.fetch(namespace=self.namespace, ids=ids)
            docs = getattr(fetched, "documents", None) or []
            return {d.id for d in docs}
        except Exception:
            return set()

    # Document-schema indexes embed text server-side, so we override add_chunks
    # to send TEXT documents (not pre-computed vectors) through the documents API.
    def add_chunks(self, chunks: List[Chunk]) -> int:
        if not chunks:
            return 0
        try:
            existing = self._existing_ids([c.id for c in chunks])
        except Exception:
            existing = set()
        new_chunks = [c for c in chunks if c.id not in existing]
        if not new_chunks:
            logger.info("No new chunks to add (all %d already indexed)", len(chunks))
            return 0
        added = 0
        for batch in _batched(new_chunks, config.EMBED_BATCH_SIZE):
            documents = [{
                "_id": c.id,
                self.TEXT_FIELD: c.text,
                "source_file": c.source_file,
                "page": c.page,
            } for c in batch]
            resp = self._index.documents.upsert(
                namespace=self.namespace, documents=documents,
            )
            added += int(getattr(resp, "upserted_count", 0) or len(batch))
            logger.info("Indexed %d/%d chunks", added, len(new_chunks))
        return added

    def _upsert(self, ids, texts, vectors, metadatas) -> None:  # pragma: no cover
        # Not used (add_chunks is overridden for the documents API).
        raise NotImplementedError

    def list_sources(self) -> List[str]:
        from pinecone import EmbedQuery
        try:
            res = self._index.documents.search(
                namespace=self.namespace, top_k=1000,
                score_by=[EmbedQuery(field=self.TEXT_FIELD, query="lecture")],
                include_fields=["source_file"],
            )
            names = {m.get("source_file") for m in res.matches}
            return sorted(n for n in names if n)
        except Exception as e:
            logger.debug("list_sources failed: %s", e)
            return []

    def delete_source(self, source_file: str) -> int:
        before = self.count()
        try:
            self._index.documents.delete(
                namespace=self.namespace,
                filter={"source_file": {"$eq": source_file}},
            )
        except Exception:
            return 0
        return max(0, before - self.count())

    def query(self, text: str, k: Optional[int] = None,
              sources: Optional[List[str]] = None) -> List[dict]:
        from pinecone import EmbedQuery
        k = config.TOP_K if k is None else k
        flt = {"source_file": {"$in": list(sources)}} if sources else None
        try:
            res = self._index.documents.search(
                namespace=self.namespace, top_k=k,
                score_by=[EmbedQuery(field=self.TEXT_FIELD, query=text)],
                include_fields=[self.TEXT_FIELD, "source_file", "page"],
                filter=flt,
            )
            matches = res.matches
        except Exception as e:
            logger.warning("Pinecone search failed: %s", e)
            return []
        out: List[dict] = []
        for m in matches:
            out.append({
                "text": m.get(self.TEXT_FIELD) or "",
                "source_file": m.get("source_file") or "?",
                "page": m.get("page") if m.get("page") is not None else "?",
                "distance": 1.0 - float(getattr(m, "score", 0.0) or 0.0),
            })
        return out


# ===========================================================================
# Factory + backward-compatible alias
# ===========================================================================
def make_vectorstore(embedder: Embedder):
    """Return the vector store chosen by config.VECTOR_BACKEND."""
    if config.VECTOR_BACKEND == "pinecone":
        return PineconeVectorStore(embedder)
    return ChromaVectorStore(embedder)


# Existing code/tests import ``VectorStore`` and expect the local Chroma store.
VectorStore = ChromaVectorStore
