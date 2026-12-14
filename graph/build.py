"""Wire the real tool handlers into a Router (used by the Streamlit app)."""

from __future__ import annotations

from graph.router import Handlers, Router
from rag.answer import answer_question
from tools.quiz import generate_quiz
from tools.summarize import summarize_topic
from tools.translate import translate_to_chinese
from vision.notes import check_notes


def make_router(store, client, *, last_answer_getter=None, sources_getter=None) -> Router:
    """Create a Router bound to the given vector store and NVIDIA client.

    Args:
        store: VectorStore for retrieval.
        client: NvidiaClient (may be unavailable -> tools fall back).
        last_answer_getter: optional callable returning the most recent answer
            text, so a bare "translate that" translates the last answer.
        sources_getter: optional callable returning the list of document
            filenames to scope retrieval to (None/[] = search everything).
    """

    def _scope():
        return sources_getter() if sources_getter is not None else None

    def _answer(text):
        res = answer_question(store, text, client=client, sources=_scope())
        return {"kind": "answer", "answer": res.answer,
                "citations": res.citations(), "used_fallback": res.used_fallback}

    def _summarize(text):
        out = summarize_topic(store, text, client=client, sources=_scope())
        out["kind"] = "summary"
        return out

    def _quiz(text):
        out = generate_quiz(store, text, client=client, sources=_scope())
        out["kind"] = "quiz"
        return out

    def _translate(text):
        # If the user didn't give text to translate, use the last answer.
        payload = text
        if last_answer_getter is not None and len(text.split()) <= 3:
            payload = last_answer_getter() or text
        out = translate_to_chinese(payload, client=client)
        out["kind"] = "translation"
        return out

    def _image(image_bytes):
        out = check_notes(image_bytes, store=store, client=client)
        out["kind"] = "notes_check"
        return out

    handlers = Handlers(answer=_answer, summarize=_summarize, quiz=_quiz,
                        translate=_translate, image=_image)
    return Router(handlers, client=client)
