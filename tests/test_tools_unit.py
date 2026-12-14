"""Tests for seq2seq tools: summarize, quiz, translate (mocked, offline)."""

import json

from tools.quiz import QuizQuestion, _parse_quiz, generate_quiz
from tools.summarize import summarize_topic
from tools.translate import translate_to_chinese


class FakeStore:
    def __init__(self, rows):
        self._rows = rows

    def query(self, text, k=None, sources=None):
        return self._rows[: (k or len(self._rows))]


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def available(self):
        return True

    def chat(self, system, user, model=None, temperature=None, max_tokens=None):
        self.calls.append({"system": system, "user": user, "model": model})
        return self.reply


ROWS = [
    {"text": "Decision trees split data by feature thresholds.",
     "source_file": "Decision_Trees.pdf", "page": 4, "distance": 0.4},
    {"text": "A tree has root, internal and leaf nodes.",
     "source_file": "Decision_Trees.pdf", "page": 5, "distance": 0.45},
]


# -- summarize ---------------------------------------------------------------
def test_summarize_uses_llm_and_cites():
    store = FakeStore(ROWS)
    client = FakeClient("- Decision trees split data [1]\n- They have nodes [2]")
    out = summarize_topic(store, "decision trees", client=client)
    assert out["used_fallback"] is False
    assert "[1]" in out["summary"]
    assert out["citations"] == ["Decision_Trees.pdf p.4", "Decision_Trees.pdf p.5"]
    assert "Slide excerpts" in client.calls[0]["user"]


def test_summarize_fallback_without_client():
    store = FakeStore(ROWS)
    out = summarize_topic(store, "decision trees", client=None)
    assert out["used_fallback"] is True
    assert "Decision_Trees.pdf p.4" in out["summary"]


def test_summarize_no_passages():
    out = summarize_topic(FakeStore([]), "quantum physics", client=FakeClient("x"))
    assert "isn't covered" in out["summary"].lower()


# -- quiz --------------------------------------------------------------------
def _quiz_json(n=2):
    items = [{
        "question": f"Q{i}: what splits data?",
        "options": ["Thresholds", "Colors", "Names", "Luck"],
        "answer_index": 0,
        "explanation": "Trees split on feature thresholds.",
        "citation": "Decision_Trees.pdf p.4",
    } for i in range(n)]
    return json.dumps(items)


def test_quiz_parses_structured_questions():
    store = FakeStore(ROWS)
    client = FakeClient(_quiz_json(3))
    out = generate_quiz(store, "decision trees", n=3, client=client)
    assert out["used_fallback"] is False
    assert len(out["questions"]) == 3
    q = out["questions"][0]
    assert isinstance(q, QuizQuestion)
    assert len(q.options) == 4
    assert 0 <= q.answer_index <= 3


def test_quiz_parser_tolerates_prose_around_json():
    text = "Sure! Here you go:\n" + _quiz_json(1) + "\nHope that helps."
    qs = _parse_quiz(text)
    assert len(qs) == 1
    assert qs[0].options[0] == "Thresholds"


def test_quiz_parser_handles_bad_json():
    assert _parse_quiz("not json at all") == []


def test_quiz_fallback_without_client():
    out = generate_quiz(FakeStore(ROWS), "decision trees", client=None)
    assert out["used_fallback"] is True
    assert out["questions"] == []


# -- translate ---------------------------------------------------------------
def test_translate_calls_client():
    client = FakeClient("决策树是一种用于分类和回归的模型。")
    out = translate_to_chinese("A decision tree is a model.", client=client)
    assert out["used_fallback"] is False
    assert out["translation"].startswith("决策树")


def test_translate_empty_input():
    out = translate_to_chinese("   ", client=FakeClient("x"))
    assert out["translation"] == ""


def test_translate_without_client():
    out = translate_to_chinese("hello", client=None)
    assert out["used_fallback"] is True


def test_translate_dedicated_model_selected():
    import config

    client = FakeClient("你好")
    translate_to_chinese("hi", client=client, use_dedicated=True)
    # When use_dedicated, the configured TRANSLATE_MODEL should be passed.
    assert client.calls[0]["model"] == config.TRANSLATE_MODEL
