"""LangGraph router: classify a user request, then dispatch to the right tool.

Routes:
  - "answer"     -> RAG grounded answer (rag.answer.answer_question)
  - "summarize"  -> topic summary (tools.summarize.summarize_topic)
  - "quiz"       -> quiz generation (tools.quiz.generate_quiz)
  - "translate"  -> EN->ZH translation (tools.translate.translate_to_chinese)
  - "image"      -> handwritten-notes check (vision.notes.check_notes)

The graph has two nodes: ``classify`` -> ``dispatch``. Classification uses the
chat model when available (robust to phrasing) and a keyword heuristic as a
fast, offline fallback. The classifier intent can also be forced by the UI
(e.g. the user pressed the "Quiz" button), which skips LLM classification.

This mirrors the RAD course's LangGraph tool-routing lab: a StateGraph that
conditionally directs work to specialized handlers.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, Optional, TypedDict

logger = logging.getLogger("studymate")

ROUTES = ("answer", "summarize", "quiz", "translate", "image")

_CLASSIFY_SYSTEM = (
    "You label a student's request with EXACTLY ONE word from this set: "
    "answer, summarize, quiz, translate, image. Rules: 'summarize'/'summary' "
    "-> summarize; 'quiz'/'test me'/'questions' -> quiz; 'translate'/'chinese' "
    "-> translate; anything about an uploaded picture/photo/handwriting -> "
    "image; otherwise a normal question -> answer. Reply with ONLY the label."
)

_KEYWORDS = {
    "quiz": ("quiz", "test me", "questions", "mcq", "practice"),
    "summarize": ("summarize", "summary", "summarise", "overview", "tldr", "key points"),
    "translate": ("translate", "translation", "chinese", "中文", "mandarin"),
    "image": ("image", "photo", "picture", "handwriting", "handwritten", "scan", "my notes photo"),
}


def classify_keyword(text: str) -> str:
    """Fast offline classifier by keyword; defaults to 'answer'."""
    t = (text or "").lower()
    for route, words in _KEYWORDS.items():
        if any(w in t for w in words):
            return route
    return "answer"


def classify(text: str, *, client=None, has_image: bool = False) -> str:
    """Classify a request into one of ROUTES.

    If an image is attached, always route to 'image'. Otherwise use the LLM
    classifier when available, falling back to keywords.
    """
    if has_image:
        return "image"
    if client is not None and getattr(client, "available", lambda: False)():
        try:
            label = client.chat(_CLASSIFY_SYSTEM, text or "", max_tokens=8).strip().lower()
            label = re.sub(r"[^a-z]", "", label)
            if label in ROUTES:
                return label
        except Exception:
            pass
    return classify_keyword(text)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
class RouterState(TypedDict, total=False):
    """State flowing through the LangGraph."""

    text: str            # the user's text request
    image_bytes: bytes   # optional uploaded image
    has_image: bool
    route: str           # filled by classify node
    result: Dict[str, Any]  # filled by dispatch node


# A Handlers bundle lets tests inject fakes and the app inject real functions.
class Handlers:
    def __init__(self, *, answer, summarize, quiz, translate, image):
        self.answer = answer
        self.summarize = summarize
        self.quiz = quiz
        self.translate = translate
        self.image = image

    def dispatch(self, route: str, state: RouterState) -> Dict[str, Any]:
        text = state.get("text", "")
        if route == "summarize":
            return self.summarize(text)
        if route == "quiz":
            return self.quiz(text)
        if route == "translate":
            return self.translate(text)
        if route == "image":
            return self.image(state.get("image_bytes"))
        return self.answer(text)


def build_graph(handlers: Handlers, *, client=None):
    """Build and compile the LangGraph StateGraph (classify -> dispatch)."""
    from langgraph.graph import END, START, StateGraph

    def classify_node(state: RouterState) -> RouterState:
        route = classify(
            state.get("text", ""), client=client,
            has_image=bool(state.get("has_image") or state.get("image_bytes")),
        )
        return {"route": route}

    def dispatch_node(state: RouterState) -> RouterState:
        route = state.get("route", "answer")
        return {"result": handlers.dispatch(route, state)}

    graph = StateGraph(RouterState)
    graph.add_node("classify", classify_node)
    graph.add_node("dispatch", dispatch_node)
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "dispatch")
    graph.add_edge("dispatch", END)
    return graph.compile()


class Router:
    """Convenience wrapper around the compiled graph."""

    def __init__(self, handlers: Handlers, *, client=None):
        self.handlers = handlers
        self.client = client
        self._app = build_graph(handlers, client=client)

    def run(self, text: str = "", *, image_bytes: Optional[bytes] = None) -> Dict[str, Any]:
        """Route one request. Returns {'route': str, 'result': dict}."""
        state: RouterState = {
            "text": text or "",
            "has_image": image_bytes is not None,
        }
        if image_bytes is not None:
            state["image_bytes"] = image_bytes
        out = self._app.invoke(state)
        return {"route": out.get("route"), "result": out.get("result")}
