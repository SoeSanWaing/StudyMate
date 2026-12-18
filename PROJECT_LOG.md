# StudyMate — Project Build Log (MiniProject-3)

A detailed, chronological record of how StudyMate was designed and built: the
goal, the staged plan, each component and how it connects, every real problem
hit and how it was solved, the design trade-offs, and the final state.

This is the "what we did and why" narrative. For usage see `README.md`; for the
course-skill mapping see `COURSE_ALIGNMENT.md`.

---

## 1. Goal

Build an AI study assistant that answers a student's questions **using only
their lecture slides**, with citations back to the exact deck and page, plus
study tools (summaries, quizzes, English→Chinese translation, and a
handwritten-notes checker). It had to run with **no local GPU** (NVIDIA NIM
cloud models), stay within a **free-tier rate limit**, and deploy to Streamlit
Community Cloud.

The driving principle throughout: **trustworthiness over cleverness** — ground
every answer in retrieved slide text, cite it, and say "not covered" rather
than invent facts.

---

## 2. Architecture overview

```
          ┌─────────── Indexing (one-time, committed) ───────────┐
PDFs ─▶ load pages ─▶ chunk (+ page citations) ─▶ embed ─▶ Chroma
          └──────────────────────────────────────────────────────┘

          ┌──────────────── Per request (LangGraph) ─────────────┐
 user ─▶ classify intent ─▶ answer | summarize | quiz | translate | notes
                              │
                   retrieve top-k slide chunks (optionally scoped
                   to selected documents) ─▶ LLM answers using ONLY
                   those chunks ─▶ cite the ones actually used
          └───────────────────────────────────────────────────────┘
```

Three model roles, all NVIDIA NIM (cloud, OpenAI-compatible endpoint):

| Role | Model |
|------|-------|
| Chat / generation | `nvidia/nemotron-3.5-lightning-30b-a3b` |
| Embeddings (RAG) | `nvidia/nemotron-3.5-embed-8b` (4096-dim) |
| Vision (handwriting) | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` |
| Translation (optional) | `nvidia/riva-translate-4b-instruct-v2` |

---

## 3. Component map

| Module | Responsibility |
|--------|----------------|
| `config.py` | Model names, limits, theme, secrets/env loader (`_get`) |
| `rate_limit.py` | Shared throttle + exponential backoff on HTTP 429 |
| `nvidia_client.py` | chat / embeddings / vision via the OpenAI SDK → NVIDIA |
| `ingest/loader.py` | Read PDFs into per-page text |
| `ingest/chunker.py` | Split pages into overlapping chunks with `source_file` + `page` |
| `ingest/index.py` | `VectorStore`: build/query/list/delete a persisted Chroma index |
| `rag/retriever.py` | Turn a question into ranked `Passage`s + a numbered context block |
| `rag/answer.py` | Grounded, cited answer; "not covered" guard; cite-only-used logic |
| `tools/summarize.py` | Topic summary (seq2seq) |
| `tools/quiz.py` | Multiple-choice quiz generation (structured JSON) |
| `tools/translate.py` | English → Simplified Chinese |
| `vision/notes.py` | Transcribe handwritten notes + check against slides |
| `graph/router.py` | LangGraph `StateGraph`: classify intent → dispatch |
| `graph/build.py` | Wire real tool handlers into the router |
| `modes.py` | Runtime mode detection + friendly error messages |
| `app.py` | Streamlit UI (sidebar library / chat / tools) |
| `build_index.py` | CLI to build + commit the Chroma index |
| `probe_models.py` | CLI to confirm the 3 models are live |

---

## 4. Build journey (staged tasks)

The project was built in layers so there was always a working slice.

**Task 0 — Scaffold + rate limiting + confirm live models.**
Created the package, a central `config.py`, and the shared rate limiter
(`throttle()` + `call_with_limit()`), then probed build.nvidia.com for live
models. (See problem #1 below — the planned default models were already
retired.)

**Task 1 — PDF loading + chunking with citations.**
`load_pdf` extracts text per page; `chunk_pages` splits into overlapping chunks,
each carrying `source_file` + `page` so answers can cite exactly.
Real numbers: 7 ML decks → 228 pages → 250 chunks.

**Task 2 — Embeddings + persisted Chroma index.**
`VectorStore` embeds chunks in batches and stores them in Chroma on disk.
The embedder is injectable so tests use an offline fake. Verified real
retrieval: "decision tree" → Decision Trees deck; "linear regression" →
Regression decks.

**Task 3 — RAG core (retrieval + grounded answer).**
`answer_question` retrieves top-k passages, then the LLM answers using only
those, citing `[n]` markers, or says "This isn't covered in the provided
slides." Verified: a question about the 2020 Olympics correctly returned
"not covered" (hallucination guard works).

**Task 4 — seq2seq tools.**
Summaries, quizzes (parsed into structured `QuizQuestion`s), and EN→ZH
translation — all grounded in retrieved slides where relevant.

**Task 5 — Multimodal notes checker.**
Upload a photo of handwriting → the vision model transcribes it; optionally it
retrieves related slides and reports Correct / Missing / Check-again with
citations. Images are downscaled (Pillow) before upload to stay small and fast.

**Task 6 — LangGraph router.**
A compiled `StateGraph` (classify → dispatch) routes each request to the right
tool. Classification uses the LLM when available with a keyword fallback.

**Task 7 — Streamlit UI (first version), then full redesign.**
First a functional three-pane UI; later a premium redesign (Inter font, indigo
design tokens, branded sidebar, chat centerpiece, collapsible tools panel).

**Task 8 — Rate-limit hardening + graceful fallbacks.**
Every NVIDIA call routes through the limiter; `modes.py` surfaces honest status
and converts raw errors (429 / timeout / 401 / 410) into friendly messages.

**Task 9 — Build + commit index, deploy prep, README, tests.**
Built and committed the Chroma index (so the deployed app starts instantly),
finalized `requirements.txt`, `.env.example`, Streamlit secrets template, and
the README.

**Task 10 — Course-alignment write-up** (`COURSE_ALIGNMENT.md`).

Later additions (post-plan, by request):
- **Library shows indexed documents** (not just the folder) + **upload**.
- **Delete a document** from the library (with confirmation).
- **Document-scope filter** to restrict answers to chosen slides.
- **Chat UX**: input below the history, fixed-height scrollable conversation.

---

## 5. Problems encountered and how they were solved

**#1 — The planned default models were retired (HTTP 410/404).**
The embedder/vision models chosen in planning no longer existed on the API.
Fix: queried the live model list and switched to confirmed-live models; added
`probe_models.py` and made every model name configurable via env / Secrets.

**#2 — Embedding model vs. committed index mismatch.**
The index was first built with a 2048-dim embedder; switching to
`nemotron-3.5-embed-8b` (4096-dim) made the old vectors incompatible.
Fix: deleted and rebuilt the index with the new embedder; documented that the
embedding model must match the committed index.

**#3 — The reasoning chat model returned blank answers.**
On long RAG prompts, the model's internal "thinking" consumed the whole token
budget, leaving `content` empty. Fix: disable thinking for chat
(`enable_thinking=False`) and fall back to `reasoning_content` if content is
empty.

**#4 — Citations showed every retrieved source, not the ones used.**
The UI listed all top-k passages, so a one-slide answer showed five sources.
Fix: parse the `[n]` markers the model actually emitted and display only those
passages (falling back to the top 1-2 if it cited none).

**#5 — Answers mixed two different course modules (C387 vs C392).**
Similar-looking intro slides from different modules were retrieved together and
the model blended them. Fix: a **document-scope filter** (Chroma metadata
`where` clause) exposed as a sidebar multiselect, plus a prompt rule forbidding
merging unrelated modules. Verified: scoped to C392, citations came only from
the C392 deck.

**#6 — Uploaded documents didn't appear in the library.**
The library listed the `data/slides/` folder, but uploads go into the Chroma
index. Fix: list documents from the index (`list_sources()`), so uploads and
built-in decks both show.

**#7 — Free-tier rate limit (≈40 requests/min).**
Fix: a process-wide throttle (≥1.6s between calls), exponential backoff on 429,
batched embeddings, and build-once/reuse indexing.

**#8 — Stale running instances caused confusion.**
Leaving multiple old Streamlit processes running (different ports) showed old
code/UI after edits. Also a cached old `config` module caused a `KeyError` on a
renamed theme key. Fixes: documented "one instance at a time, restart on
changes," and made the theme lookup defensive (merge over complete defaults so
a missing key can't crash the CSS).

**#9 — Wrong Python environment.**
`streamlit`/`pip` resolved to a conda base lacking the project's packages,
causing `ModuleNotFoundError`. Fix: always run via
`.venv\Scripts\python.exe -m streamlit run app.py`; documented in README.

---

## 6. Key design decisions & trade-offs

- **Local Chroma, committed index (Option A).** Building embeddings on first run
  would be slow and spend API calls on every cold start; committing a prebuilt
  `chroma_store/` makes the deployed app answer instantly. Trade-off: the index
  lives in git and must be rebuilt if slides or the embedder change.
- **OpenAI SDK, not LangChain, for model calls.** More direct control over the
  NVIDIA endpoint and reasoning options; LangGraph is still used for routing.
- **Thinking off for chat.** Trades a little reasoning depth for reliable,
  non-empty answers and lower latency.
- **Grounding over coverage.** The app prefers to say "not covered" than to
  answer from outside the slides — the right call for a study tool.
- **Rate limit as a shared concern.** One limiter wraps every call, so no single
  feature can blow the budget.

---

## 7. Testing

67 automated tests, all runnable offline (fake embedder + mocked clients, no API
key or network needed):

- `test_rate_limit_unit.py` — throttle spacing, backoff, non-retryable errors.
- `test_ingest_unit.py` — PDF cleaning, chunking, citations (+ real slides).
- `test_index_unit.py` — add/query/idempotency, **source scoping**, **delete**,
  `list_sources`.
- `test_rag_unit.py` — grounded answer, "not covered" guard, **cite-only-used**.
- `test_tools_unit.py` — summarize / quiz parsing / translate.
- `test_vision_unit.py` — image downscale, transcribe, check-vs-slides.
- `test_router_unit.py` — intent classification + LangGraph dispatch.
- `test_modes_unit.py` — mode detection + friendly errors.

Run: `.venv\Scripts\python.exe -m pytest -q`

---

## 8. Final state

- All features working and verified end to end with live models.
- 67 tests passing.
- Index: 8 sources (7 built-in ML decks + 1 uploaded C392 lesson), ~276 chunks.
- Deployed to Streamlit Community Cloud (secrets for the key, committed index).

### Known limitations
See the Limitations section of `README.md` — in short: answers are only as good
as the slides; text-only PDF extraction (diagrams lost); retrieval can surface a
near-miss unless scoped; free-tier rate limits; citations aren't yet
click-through to the PDF page; messy handwriting is hard.

### Possible next steps
- Click-through citations that open the PDF at the cited page.
- Automatic similarity threshold so weak cross-module matches are dropped.
- Bulk "import a folder of PDFs" button.
- Caching of embeddings/answers to further reduce API calls.
