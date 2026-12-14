"""Tests for the RAG core: retrieval formatting + grounded answers."""

import config
from rag.answer import RAGAnswer, answer_question
from rag.retriever import Passage, format_context, retrieve


class FakeStore:
    """Returns canned query results regardless of the question."""

    def __init__(self, rows):
        self._rows = rows

    def query(self, text, k=None, sources=None):
        rows = self._rows
        if sources:
            rows = [r for r in rows if r.get("source_file") in sources]
        return rows[: (k or len(rows))]


class FakeClient:
    """A chat client that echoes back a cited answer; available=True."""

    def __init__(self, reply="Decision trees split data by features [1]."):
        self.reply = reply
        self.last_user = None

    def available(self):
        return True

    def chat(self, system, user):
        self.last_user = user
        return self.reply


ROWS = [
    {"text": "Decision trees split data by feature thresholds.",
     "source_file": "Decision_Trees.pdf", "page": 4, "distance": 0.4},
    {"text": "A tree has nodes, branches and leaves.",
     "source_file": "Decision_Trees.pdf", "page": 5, "distance": 0.45},
]


def test_retrieve_builds_passages():
    store = FakeStore(ROWS)
    passages = retrieve(store, "what is a decision tree?", k=2)
    assert len(passages) == 2
    assert isinstance(passages[0], Passage)
    assert passages[0].rank == 1
    assert passages[0].citation() == "Decision_Trees.pdf p.4"


def test_format_context_numbered_with_citations():
    store = FakeStore(ROWS)
    passages = retrieve(store, "q", k=2)
    ctx = format_context(passages)
    assert "[1]" in ctx and "[2]" in ctx
    assert "Decision_Trees.pdf p.4" in ctx


def test_answer_uses_llm_when_available():
    store = FakeStore(ROWS)
    client = FakeClient()  # reply cites only [1]
    result = answer_question(store, "what is a decision tree?", client=client)
    assert isinstance(result, RAGAnswer)
    assert result.used_fallback is False
    assert "[1]" in result.answer
    # The prompt sent to the LLM must contain the retrieved context.
    assert "Decision_Trees.pdf p.4" in client.last_user
    # Only the cited passage [1] is shown, NOT every retrieved passage.
    assert result.citations() == ["Decision_Trees.pdf p.4"]
    assert result.all_citations() == ["Decision_Trees.pdf p.4", "Decision_Trees.pdf p.5"]


def test_citations_show_only_referenced_passages():
    store = FakeStore(ROWS)
    client = FakeClient(reply="Trees have nodes and leaves [2].")  # cites only [2]
    result = answer_question(store, "structure?", client=client)
    assert result.cited_ranks() == [2]
    assert result.citations() == ["Decision_Trees.pdf p.5"]


def test_citations_fallback_to_top_when_no_markers():
    # Build 5 retrieved rows so we can confirm only the top 2 show when the
    # model answered without [n] markers (no "showing everything").
    rows = [
        {"text": f"passage {i}", "source_file": f"Deck{i}.pdf", "page": i, "distance": 0.1 * i}
        for i in range(1, 6)
    ]
    store = FakeStore(rows)
    client = FakeClient(reply="Decision trees split data by features.")  # no [n]
    result = answer_question(store, "what?", client=client)
    # No markers -> only the top 2 by rank, NOT all 5.
    assert result.citations() == ["Deck1.pdf p.1", "Deck2.pdf p.2"]


def test_answer_falls_back_without_client():
    store = FakeStore(ROWS)
    result = answer_question(store, "what is a decision tree?", client=None)
    assert result.used_fallback is True
    assert "Decision_Trees.pdf p.4" in result.answer


def test_answer_falls_back_when_client_unavailable():
    class Down(FakeClient):
        def available(self):
            return False

    store = FakeStore(ROWS)
    result = answer_question(store, "q", client=Down())
    assert result.used_fallback is True


def test_no_passages_says_not_covered():
    store = FakeStore([])
    client = FakeClient()
    result = answer_question(store, "unrelated question", client=client)
    assert "isn't covered" in result.answer.lower()
    assert result.passages == []


def test_llm_exception_falls_back():
    class Boom(FakeClient):
        def chat(self, system, user):
            raise RuntimeError("network down")

    store = FakeStore(ROWS)
    result = answer_question(store, "q", client=Boom())
    assert result.used_fallback is True
    assert "Decision_Trees.pdf" in result.answer
