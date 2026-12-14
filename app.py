"""StudyMate — AI Lecture Assistant (premium redesign, Streamlit).

A unified learning workspace:
- LEFT sidebar  : branding, New Chat, source library (select + status), upload.
- CENTER        : the AI study assistant — welcome screen with suggested
                  prompts, a clean conversation, and Perplexity-style citations
                  that show ONLY the sources the answer actually used.
- RIGHT panel   : collapsible study tools (Summary, Quiz, 中文, Notes Checker).

All backend logic is preserved: NVIDIA NIM via nvidia_client, Chroma retrieval,
the LangGraph router, and every study tool. This file is presentation only.

Run (project venv):
    .venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import os
import sys

import streamlit as st

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config
from graph.build import make_router
from ingest.index import VectorStore
from ingest.loader import load_pdf
from modes import detect_modes, friendly_error
from nvidia_client import NvidiaClient

st.set_page_config(page_title="StudyMate — AI Lecture Assistant",
                   page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")

# Merge over a complete default palette so a missing/old THEME key can never
# crash the CSS (defensive against a stale cached config module).
_THEME_DEFAULTS = {
    "primary": "#4f46e5", "primary_soft": "#eef2ff", "secondary": "#2563eb",
    "background": "#f8fafc", "surface": "#ffffff", "accent": "#6366f1",
    "success": "#10b981", "text": "#1e293b", "text_muted": "#64748b",
    "border": "#e2e8f0",
}
T = {**_THEME_DEFAULTS, **getattr(config, "THEME", {})}


# ===========================================================================
# Design system (injected once): Inter font + tokens + component styles.
# ===========================================================================
def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stMarkdown, .stButton, .stTextInput,
        .stTextArea, .stRadio, .stSelectbox, .stChatInput {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .block-container {{ padding-top: 2.6rem; padding-bottom: 1rem; max-width: 1500px; }}
        header[data-testid="stHeader"] {{ background: transparent; }}

        /* --- typographic scale --- */
        .sm-h1 {{ font-size: 1.55rem; font-weight: 800; color: {T['text']};
                  letter-spacing: -0.02em; margin: 0; }}
        .sm-h2 {{ font-size: 1.05rem; font-weight: 700; color: {T['text']}; margin: 0 0 2px; }}
        .sm-muted {{ color: {T['text_muted']}; font-size: 0.86rem; }}

        /* --- brand --- */
        .sm-brand {{ display:flex; align-items:center; gap:10px; margin-bottom:4px; }}
        .sm-logo {{ width:34px; height:34px; border-radius:9px;
                    background:linear-gradient(135deg,{T['primary']},{T['secondary']});
                    display:flex; align-items:center; justify-content:center;
                    color:white; font-size:1.1rem; font-weight:800; }}
        .sm-brand-name {{ font-weight:800; font-size:1.15rem; color:{T['text']};
                          letter-spacing:-0.02em; }}
        .sm-brand-tag {{ font-size:0.72rem; color:{T['text_muted']}; margin-top:-3px; }}

        /* --- source items --- */
        .sm-src {{ display:flex; align-items:center; gap:8px; padding:8px 10px;
                   border:1px solid {T['border']}; border-radius:10px;
                   background:{T['surface']}; margin-bottom:6px; font-size:0.84rem;
                   color:{T['text']}; }}
        .sm-src.active {{ border-color:{T['primary']}; background:{T['primary_soft']}; }}
        .sm-src .doc {{ font-size:1rem; }}

        /* --- status dots --- */
        .sm-status {{ display:flex; align-items:center; gap:7px; font-size:0.8rem;
                      color:{T['text_muted']}; padding:3px 0; }}
        .dot {{ width:8px; height:8px; border-radius:50%; display:inline-block; }}
        .dot.ok {{ background:{T['success']}; }}
        .dot.warn {{ background:#f59e0b; }}

        /* --- chips / citations --- */
        .sm-chip {{ display:inline-block; background:{T['primary_soft']};
                    color:{T['primary']}; border:1px solid #c7d2fe;
                    padding:3px 10px; border-radius:999px; font-size:0.76rem;
                    font-weight:600; margin:3px 5px 0 0; }}

        /* --- welcome hero --- */
        .sm-hero {{ text-align:center; padding:34px 10px 12px; }}
        .sm-hero .big {{ font-size:1.7rem; font-weight:800; color:{T['text']};
                         letter-spacing:-0.02em; }}
        .sm-hero .sub {{ color:{T['text_muted']}; margin-top:6px; font-size:0.95rem; }}

        /* --- cards --- */
        .sm-card {{ background:{T['surface']}; border:1px solid {T['border']};
                    border-radius:14px; padding:16px 18px; box-shadow:0 1px 2px rgba(16,24,40,0.04); }}
        .sm-tool-head {{ font-weight:700; color:{T['text']}; font-size:0.98rem; }}
        .sm-tool-desc {{ color:{T['text_muted']}; font-size:0.82rem; margin-bottom:8px; }}

        /* --- buttons --- */
        .stButton > button {{ border-radius:10px; font-weight:600; border:1px solid {T['border']}; }}
        .stButton > button[kind="primary"] {{
            background:{T['primary']}; border-color:{T['primary']}; }}
        .stButton > button:hover {{ border-color:{T['primary']}; color:{T['primary']}; }}
        .stButton > button[kind="primary"]:hover {{ color:white; filter:brightness(1.05); }}

        /* chat input polish */
        .stChatInput textarea {{ border-radius:12px !important; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css()


# ===========================================================================
# Cached resources + session state
# ===========================================================================
@st.cache_resource(show_spinner=False)
def get_client() -> NvidiaClient:
    return NvidiaClient()


@st.cache_resource(show_spinner="Loading your lecture library…")
def get_store() -> VectorStore:
    client = get_client()
    store = VectorStore(embedder=client)
    if store.count() == 0 and client.available():
        try:
            store.build_from_dir(config.DATA_DIR)
        except Exception as e:  # pragma: no cover
            st.warning(f"Could not build the index automatically: {e}")
    return store


client = get_client()
store = get_store()
router = make_router(
    store, client,
    last_answer_getter=lambda: st.session_state.get("last_answer", ""),
    sources_getter=lambda: st.session_state.get("scope_sources") or None,
)

st.session_state.setdefault("chat", [])            # [{role, content, citations}]
st.session_state.setdefault("last_answer", "")
st.session_state.setdefault("quiz_questions", [])
st.session_state.setdefault("show_tools", True)
st.session_state.setdefault("pending_prompt", None)
st.session_state.setdefault("confirm_delete", None)
st.session_state.setdefault("scope_sources", [])


def _source_decks():
    """List every document in the index (built-in decks + uploads)."""
    try:
        names = store.list_sources()
        if names:
            return names
    except Exception:
        pass
    # Fallback to the folder if the index can't be read.
    from pathlib import Path

    d = Path(config.DATA_DIR)
    return sorted(p.name for p in d.glob("*.pdf")) if d.is_dir() else []


def _pretty(name: str) -> str:
    """Human-friendly deck title from a filename."""
    base = name.rsplit(".", 1)[0]
    base = base.replace("_", " ")
    return base


def _citations_html(cits) -> str:
    if not cits:
        return ""
    chips = "".join(f"<span class='sm-chip'>🔖 {c}</span>" for c in cits)
    return f"<div style='margin-top:8px'>{chips}</div>"


# ===========================================================================
# SIDEBAR — Library & navigation
# ===========================================================================
with st.sidebar:
    st.markdown(
        "<div class='sm-brand'><div class='sm-logo'>🎓</div>"
        "<div><div class='sm-brand-name'>StudyMate</div>"
        "<div class='sm-brand-tag'>AI Lecture Assistant</div></div></div>",
        unsafe_allow_html=True,
    )
    st.write("")

    if st.button("✦  New chat", use_container_width=True, type="primary"):
        st.session_state.chat = []
        st.session_state.last_answer = ""
        st.rerun()

    st.markdown("<div class='sm-h2' style='margin-top:14px'>📚 Lecture Library</div>",
                unsafe_allow_html=True)
    decks = _source_decks()
    query = st.text_input("Search materials", placeholder="Search materials…",
                          label_visibility="collapsed")
    shown = [d for d in decks if query.lower() in d.lower()] if query else decks
    st.caption(f"{len(shown)} of {len(decks)} documents")
    for name in shown:
        row = st.columns([0.82, 0.18])
        with row[0]:
            st.markdown(
                f"<div class='sm-src'><span class='doc'>📄</span>"
                f"<span>{_pretty(name)}</span></div>",
                unsafe_allow_html=True,
            )
        with row[1]:
            if st.button("🗑", key=f"del_{name}", help=f"Delete {name}",
                         use_container_width=True):
                st.session_state.confirm_delete = name
                st.rerun()

    # Confirmation step before actually deleting a document.
    pending = st.session_state.get("confirm_delete")
    if pending and pending in decks:
        st.warning(f"Remove “{_pretty(pending)}” from the library? "
                   "Its slides will no longer be searchable.")
        cc = st.columns(2)
        if cc[0].button("Delete", key="confirm_del_yes",
                        type="primary", use_container_width=True):
            removed = store.delete_source(pending)
            st.session_state.confirm_delete = None
            st.toast(f"Removed {_pretty(pending)} ({removed} chunks)", icon="🗑️")
            st.rerun()
        if cc[1].button("Cancel", key="confirm_del_no", use_container_width=True):
            st.session_state.confirm_delete = None
            st.rerun()

    # Scope selector — restrict answers to chosen documents so a question about
    # one module doesn't pull in similar chunks from another.
    st.markdown("<div class='sm-h2' style='margin-top:12px'>🎯 Answer from</div>",
                unsafe_allow_html=True)
    scope = st.multiselect(
        "Limit to documents",
        options=decks,
        default=st.session_state.get("scope_sources", []),
        format_func=_pretty,
        placeholder="All documents",
        label_visibility="collapsed",
    )
    st.session_state.scope_sources = scope
    st.caption("Searching: " + ("all documents" if not scope
                                else ", ".join(_pretty(s) for s in scope)))

    st.markdown("<div class='sm-h2' style='margin-top:12px'>⬆️ Add material</div>",
                unsafe_allow_html=True)
    up = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
    if up is not None:
        size_mb = up.size / (1024 * 1024)
        already = up.name in set(decks)
        if size_mb > config.MAX_UPLOAD_MB:
            st.error(f"Too large ({size_mb:.1f} MB). Max {config.MAX_UPLOAD_MB} MB.")
        elif already:
            st.info(f"“{up.name}” is already in your library.")
        else:
            st.caption("Click to index this file so you can ask about it:")
            if st.button(f"➕ Add “{up.name}” to library",
                         use_container_width=True, type="primary"):
                with st.spinner(f"Indexing {up.name}…"):
                    tmp = os.path.join(_ROOT, "uploads")
                    os.makedirs(tmp, exist_ok=True)
                    path = os.path.join(tmp, up.name)
                    with open(path, "wb") as f:
                        f.write(up.getbuffer())
                    added = store.add_uploaded(load_pdf(path))
                st.toast(f"Added {added} chunks from {up.name}", icon="✅")
                st.rerun()

    # Subtle status — small dots, not loud badges.
    st.markdown("<div class='sm-h2' style='margin-top:14px'>Status</div>",
                unsafe_allow_html=True)
    modes = detect_modes(client, store)
    ai_dot = "ok" if modes.llm_available else "warn"
    ai_txt = "AI online" if modes.llm_available else f"Offline — {modes.llm_reason}"
    vis_ok = modes.llm_available and modes.vision_configured
    st.markdown(
        f"<div class='sm-status'><span class='dot {ai_dot}'></span>{ai_txt}</div>"
        f"<div class='sm-status'><span class='dot ok'></span>"
        f"{modes.index_chunks} slide chunks indexed</div>"
        f"<div class='sm-status'><span class='dot {'ok' if vis_ok else 'warn'}'></span>"
        f"Vision {'ready' if vis_ok else 'unavailable'}</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.session_state.show_tools = st.toggle("Show study tools",
                                            value=st.session_state.show_tools)


# ===========================================================================
# Shared render helpers
# ===========================================================================
def append_result(result: dict) -> None:
    """Append a router result to chat state (no rendering here)."""
    kind = result.get("kind")
    if kind == "answer":
        text = result.get("answer", "")
        st.session_state.last_answer = text
        st.session_state.chat.append({"role": "assistant", "content": text,
                                      "citations": result.get("citations")})
    elif kind == "summary":
        text = result.get("summary", "")
        st.session_state.last_answer = text
        st.session_state.chat.append({"role": "assistant",
                                      "content": f"**Summary**\n\n{text}",
                                      "citations": result.get("citations")})
    elif kind == "translation":
        text = result.get("translation", "")
        st.session_state.chat.append({"role": "assistant",
                                      "content": f"**中文翻译**\n\n{text}"})
    elif kind == "quiz":
        qs = result.get("questions", [])
        st.session_state.quiz_questions = qs
        st.session_state.chat.append({
            "role": "assistant",
            "content": f"Generated **{len(qs)}** quiz questions — open the "
                       f"**Quiz** tab to try them. →"})
    elif kind == "notes_check":
        st.session_state.chat.append({
            "role": "assistant",
            "content": "Upload a handwritten-notes image in the **Notes** tab. →"})
    else:
        st.session_state.chat.append({"role": "assistant", "content": str(result)})


def process_prompt(prompt: str) -> None:
    """Run one turn and append the user + assistant messages to state.

    Rendering happens afterwards from session state inside the scroll panel,
    so nothing is drawn twice and the page height stays fixed.
    """
    st.session_state.chat.append({"role": "user", "content": prompt})
    try:
        with st.spinner("Searching your slides…"):
            out = router.run(prompt)
        append_result(out.get("result") or {})
    except Exception as e:
        st.session_state.chat.append({"role": "assistant", "content": friendly_error(e)})


# ===========================================================================
# MAIN — chat centerpiece (+ optional tools panel)
# ===========================================================================
if st.session_state.show_tools:
    col_chat, col_tools = st.columns([2.1, 1.25], gap="large")
else:
    col_chat = st.container()
    col_tools = None

with col_chat:
    st.markdown("<div class='sm-h1'>Study Assistant</div>", unsafe_allow_html=True)
    st.markdown("<div class='sm-muted'>Answers are grounded in your lecture "
                "slides, with sources cited.</div>", unsafe_allow_html=True)
    st.write("")

    # Welcome / empty state with suggested prompts.
    if not st.session_state.chat:
        st.markdown(
            "<div class='sm-hero'><div class='big'>👋 Ask your lectures anything</div>"
            "<div class='sub'>Grounded answers with citations · summaries · quizzes · "
            "Chinese translation · handwritten-notes checking</div></div>",
            unsafe_allow_html=True,
        )
        st.caption("Try one of these:")
        suggestions = [
            "What is a decision tree?",
            "Summarize data preparation",
            "Quiz me on linear regression",
            "Explain the steps of model building",
        ]
        sc = st.columns(2)
        for i, s in enumerate(suggestions):
            if sc[i % 2].button(s, use_container_width=True, key=f"sugg{i}"):
                st.session_state.pending_prompt = s
                st.rerun()

    # A clicked suggestion is handled first (updates state), then we rerun so
    # the new turn shows in the history panel below.
    if st.session_state.pending_prompt:
        p = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        process_prompt(p)
        st.rerun()

    # Conversation in a fixed-height, internally-scrolling panel so the page
    # never grows forever: newest at the bottom, scroll up for older turns.
    if st.session_state.chat:
        history = st.container(height=460)
        with history:
            for msg in st.session_state.chat:
                avatar = "🧑‍🎓" if msg["role"] == "user" else "🎓"
                with st.chat_message(msg["role"], avatar=avatar):
                    st.markdown(msg["content"])
                    if msg.get("citations"):
                        st.markdown(_citations_html(msg["citations"]),
                                    unsafe_allow_html=True)

    # Input sits BELOW the conversation (ChatGPT-style). Processing a typed
    # prompt updates state then reruns so it appears in the panel above.
    incoming = st.chat_input("Ask about your lectures, or try 'summarize …', "
                             "'quiz me on …', 'translate …'")
    if incoming:
        process_prompt(incoming)
        st.rerun()


# ===========================================================================
# RIGHT — study tools (collapsible)
# ===========================================================================
if col_tools is not None:
    with col_tools:
        st.markdown("<div class='sm-h2'>🛠️ Study Tools</div>", unsafe_allow_html=True)
        st.markdown("<div class='sm-muted'>Generate study aids from your slides.</div>",
                    unsafe_allow_html=True)
        st.write("")
        t_sum, t_quiz, t_trans, t_notes = st.tabs(
            ["📝 Summary", "❓ Quiz", "🀄 中文", "✍️ Notes"])

        # Summary ----------------------------------------------------------
        with t_sum:
            st.markdown("<div class='sm-tool-head'>Topic summary</div>"
                        "<div class='sm-tool-desc'>A concise, cited revision summary.</div>",
                        unsafe_allow_html=True)
            topic = st.text_input("Topic", key="sum_topic",
                                  placeholder="e.g. decision trees",
                                  label_visibility="collapsed")
            if st.button("Generate summary", key="sum_btn",
                         use_container_width=True, type="primary") and topic:
                with st.spinner("Summarizing…"):
                    out = router.run(f"summarize {topic}")["result"]
                st.markdown(f"<div class='sm-card'>{out.get('summary','')}</div>",
                            unsafe_allow_html=True)
                st.markdown(_citations_html(out.get("citations")), unsafe_allow_html=True)
            elif not topic:
                st.caption("Enter a topic to generate a structured summary.")

        # Quiz -------------------------------------------------------------
        with t_quiz:
            st.markdown("<div class='sm-tool-head'>Practice quiz</div>"
                        "<div class='sm-tool-desc'>Multiple-choice questions from your slides.</div>",
                        unsafe_allow_html=True)
            qtopic = st.text_input("Quiz topic", key="quiz_topic",
                                   placeholder="e.g. regression",
                                   label_visibility="collapsed")
            if st.button("Generate quiz", key="quiz_btn",
                         use_container_width=True, type="primary") and qtopic:
                with st.spinner("Writing questions…"):
                    out = router.run(f"quiz me on {qtopic}")["result"]
                st.session_state.quiz_questions = out.get("questions", [])
            questions = st.session_state.quiz_questions
            if not questions:
                st.caption("Generate a quiz to see interactive questions here.")
            for i, q in enumerate(questions):
                st.markdown(f"**Q{i+1}. {q.question}**")
                choice = st.radio("opts", q.options, key=f"q{i}", index=None,
                                  label_visibility="collapsed")
                if choice is not None:
                    if q.options.index(choice) == q.answer_index:
                        st.success(f"✓ Correct. {q.explanation}  _{q.citation}_")
                    else:
                        correct = q.options[q.answer_index]
                        st.error(f"✗ Answer: **{correct}**. {q.explanation}  _{q.citation}_")
                st.divider()

        # Translation ------------------------------------------------------
        with t_trans:
            st.markdown("<div class='sm-tool-head'>English → 中文</div>"
                        "<div class='sm-tool-desc'>Translate the latest answer or your own text.</div>",
                        unsafe_allow_html=True)
            default_text = st.session_state.get("last_answer", "")
            to_translate = st.text_area("Text", value=default_text, key="trans_text",
                                        height=150, label_visibility="collapsed")
            if st.button("翻译成中文", key="trans_btn",
                         use_container_width=True, type="primary") and to_translate.strip():
                with st.spinner("Translating…"):
                    from tools.translate import translate_to_chinese
                    res = translate_to_chinese(to_translate, client=client)
                st.markdown(f"<div class='sm-card'>{res.get('translation','')}</div>",
                            unsafe_allow_html=True)
            elif not default_text:
                st.caption("Ask a question first, or paste text to translate.")

        # Notes checker ----------------------------------------------------
        with t_notes:
            st.markdown("<div class='sm-tool-head'>Handwritten notes checker</div>"
                        "<div class='sm-tool-desc'>Transcribe your notes and check them "
                        "against the slides.</div>", unsafe_allow_html=True)
            img = st.file_uploader("Notes image", type=["png", "jpg", "jpeg"],
                                   key="notes_img", label_visibility="collapsed")
            mode = st.radio("Action", ["Transcribe", "Check against slides"],
                            horizontal=True, key="notes_mode")
            if img is not None and st.button("Run", key="notes_btn",
                                             use_container_width=True, type="primary"):
                data = img.getvalue()
                with st.spinner("Reading your notes…"):
                    if mode == "Transcribe":
                        from vision.notes import transcribe_notes
                        res = transcribe_notes(data, client=client)
                        st.markdown("**Transcription**")
                        st.markdown(f"<div class='sm-card'>{res.get('text') or res.get('note','—')}</div>",
                                    unsafe_allow_html=True)
                    else:
                        from vision.notes import check_notes
                        res = check_notes(data, store=store, client=client)
                        st.markdown("**Transcription**")
                        st.markdown(f"<div class='sm-card'>{res.get('transcription','—')}</div>",
                                    unsafe_allow_html=True)
                        if res.get("review"):
                            st.markdown("**Review**")
                            st.markdown(f"<div class='sm-card'>{res['review']}</div>",
                                        unsafe_allow_html=True)
                            st.markdown(_citations_html(res.get("citations")),
                                        unsafe_allow_html=True)
                        elif res.get("note"):
                            st.info(res["note"])
            elif img is None:
                st.caption("Upload a photo of your handwritten notes to begin.")
