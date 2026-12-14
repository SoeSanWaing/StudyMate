"""Tests for the LangGraph router: classification + dispatch."""

from graph.router import Handlers, Router, classify, classify_keyword


# -- keyword classifier ------------------------------------------------------
def test_keyword_classify():
    assert classify_keyword("summarize decision trees") == "summarize"
    assert classify_keyword("quiz me on regression") == "quiz"
    assert classify_keyword("translate this to chinese") == "translate"
    assert classify_keyword("what is entropy?") == "answer"
    assert classify_keyword("read my handwriting photo") == "image"


def test_classify_image_wins_when_image_present():
    assert classify("summarize this", has_image=True) == "image"


class FakeClient:
    def __init__(self, label):
        self.label = label

    def available(self):
        return True

    def chat(self, system, user, model=None, temperature=None, max_tokens=None):
        return self.label


def test_classify_uses_llm_when_available():
    # LLM says "quiz" even though keywords wouldn't catch this phrasing.
    assert classify("give me five practice problems", client=FakeClient("quiz")) == "quiz"


def test_classify_llm_bad_label_falls_back_to_keywords():
    # LLM returns garbage -> fall back to keyword (which sees 'summary').
    assert classify("make a summary", client=FakeClient("nonsense")) == "summarize"


# -- dispatch via the compiled graph -----------------------------------------
def _handlers(log):
    return Handlers(
        answer=lambda t: log.append(("answer", t)) or {"kind": "answer"},
        summarize=lambda t: log.append(("summarize", t)) or {"kind": "summary"},
        quiz=lambda t: log.append(("quiz", t)) or {"kind": "quiz"},
        translate=lambda t: log.append(("translate", t)) or {"kind": "translation"},
        image=lambda b: log.append(("image", b)) or {"kind": "notes_check"},
    )


def test_router_routes_to_answer():
    log = []
    r = Router(_handlers(log))
    out = r.run("what is a decision tree?")
    assert out["route"] == "answer"
    assert out["result"]["kind"] == "answer"
    assert log[-1][0] == "answer"


def test_router_routes_to_quiz():
    log = []
    r = Router(_handlers(log))
    out = r.run("quiz me on regression")
    assert out["route"] == "quiz"
    assert out["result"]["kind"] == "quiz"


def test_router_routes_image_when_bytes_present():
    log = []
    r = Router(_handlers(log))
    out = r.run("check my notes", image_bytes=b"\x89PNG...")
    assert out["route"] == "image"
    assert out["result"]["kind"] == "notes_check"
    assert log[-1][0] == "image"


def test_router_routes_translate():
    log = []
    r = Router(_handlers(log))
    out = r.run("translate that to chinese")
    assert out["route"] == "translate"


def test_router_routes_summarize():
    log = []
    r = Router(_handlers(log))
    out = r.run("summarize data preparation")
    assert out["route"] == "summarize"
