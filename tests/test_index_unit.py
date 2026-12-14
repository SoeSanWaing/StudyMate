"""Tests for the Chroma VectorStore with a fake (offline) embedder."""

import hashlib
from typing import List

import pytest

from ingest.chunker import Chunk
from ingest.loader import PageText
from ingest.index import VectorStore


class FakeEmbedder:
    """Deterministic, offline embedder: hashes text into a small fixed vector.

    Same text -> same vector, and similar texts share leading words -> closer
    vectors, which is enough to test retrieval ordering without a network.
    """

    DIM = 32

    def embed(self, texts: List[str], *, input_type: str = "passage") -> List[List[float]]:
        out = []
        for t in texts:
            vec = [0.0] * self.DIM
            for word in t.lower().split():
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                vec[h % self.DIM] += 1.0
            # L2 normalize so cosine distance behaves.
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out


@pytest.fixture()
def store(tmp_path):
    return VectorStore(embedder=FakeEmbedder(), persist_dir=str(tmp_path / "chroma"),
                       collection="test")


def _chunks():
    return [
        Chunk(id="d:1:0", text="decision trees split data by feature thresholds",
              source_file="Decision_Trees.pdf", page=1),
        Chunk(id="r:2:0", text="linear regression fits a line minimizing squared error",
              source_file="Regression.pdf", page=2),
        Chunk(id="p:3:0", text="data preparation handles missing values and scaling",
              source_file="Data_Prep.pdf", page=3),
    ]


def test_add_and_count(store):
    added = store.add_chunks(_chunks())
    assert added == 3
    assert store.count() == 3
    assert store.is_built() is True


def test_add_is_idempotent(store):
    store.add_chunks(_chunks())
    added_again = store.add_chunks(_chunks())  # same ids
    assert added_again == 0
    assert store.count() == 3


def test_query_returns_citation_fields(store):
    store.add_chunks(_chunks())
    results = store.query("decision tree feature split", k=2)
    assert len(results) >= 1
    top = results[0]
    assert set(top.keys()) == {"text", "source_file", "page", "distance"}
    # The decision-trees chunk should rank first for this query.
    assert top["source_file"] == "Decision_Trees.pdf"
    assert top["page"] == 1


def test_query_empty_store_returns_empty(store):
    assert store.query("anything") == []


def test_query_scoped_to_single_source(store):
    store.add_chunks(_chunks())
    # Restrict to the regression deck only — results must not include others.
    results = store.query("anything at all", k=5, sources=["Regression.pdf"])
    assert len(results) >= 1
    assert all(r["source_file"] == "Regression.pdf" for r in results)


def test_query_scoped_to_multiple_sources(store):
    store.add_chunks(_chunks())
    results = store.query("anything", k=5,
                          sources=["Regression.pdf", "Data_Prep.pdf"])
    files = {r["source_file"] for r in results}
    assert files <= {"Regression.pdf", "Data_Prep.pdf"}
    assert "Decision_Trees.pdf" not in files


def test_build_from_dir_skips_when_built(store, monkeypatch):
    store.add_chunks(_chunks())
    # Already built -> build_from_dir should skip and add nothing.
    added = store.build_from_dir(directory="data/slides")  # dir irrelevant; skipped
    assert added == 0


def test_list_sources_returns_distinct_files(store):
    store.add_chunks(_chunks())
    sources = store.list_sources()
    assert sources == ["Data_Prep.pdf", "Decision_Trees.pdf", "Regression.pdf"]


def test_delete_source_removes_only_that_file(store):
    store.add_chunks(_chunks())
    assert store.count() == 3
    removed = store.delete_source("Decision_Trees.pdf")
    assert removed == 1
    assert store.count() == 2
    assert "Decision_Trees.pdf" not in store.list_sources()
    # Other docs remain.
    assert "Regression.pdf" in store.list_sources()


def test_delete_source_unknown_file_noop(store):
    store.add_chunks(_chunks())
    assert store.delete_source("Nope.pdf") == 0
    assert store.count() == 3


def test_add_uploaded_namespaces_ids(store):
    pages = [PageText(source_file="my_notes.pdf", page=1,
                      text="support vector machines maximize the margin " * 20)]
    added = store.add_uploaded(pages)
    assert added >= 1
    got = store._col.get()
    assert any(str(i).startswith("upload:") for i in got["ids"])
