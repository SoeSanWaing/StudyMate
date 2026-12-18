# StudyMate — Multimodal RAG Study Companion

A NotebookLM-style study assistant over your Machine Learning lecture slides.
Ask questions and get answers **grounded in the slides with citations**, plus
study tools: topic **summaries**, **quizzes**, **English→Chinese translation**,
and a **handwritten-notes checker** that reads a photo of your notes and checks
them against the slides.

Built for the NVIDIA **Rapid Application Development with LLMs** course. No GPU
needed — all models run on NVIDIA's cloud (NIM).

## What it demonstrates (course skills)

| Feature | Technique |
|--------|-----------|
| Answers grounded in slides + citations | **RAG** (embeddings + retrieval) |
| Local vector store | **Chroma** (persisted, committed) |
| Summaries, quizzes, EN→ZH translation | **seq2seq** generation |
| Handwritten-notes transcribe + check | **Multimodal** (vision model) |
| Routing a request to the right tool | **LangGraph** orchestration |
| Cloud models, deployable app | **LLM serving / deployment** |

**Accuracy principle:** answers are generated ONLY from retrieved slide text; if
the slides don't cover something, StudyMate says so instead of inventing an
answer.

## Models (NVIDIA NIM, confirmed live)

| Role | Model |
|------|-------|
| Chat / generation | `nvidia/nemotron-3.5-lightning-30b-a3b` |
| Embeddings (RAG retrieval) | `nvidia/nemotron-3.5-embed-8b` (4096-dim) |
| Vision (handwritten notes) | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` |
| Translation (optional) | `nvidia/riva-translate-4b-instruct-v2` |

> Models retire over time. If one returns HTTP 410, pick a live one from
> build.nvidia.com and set it in `.env` / Streamlit Secrets.
> **The embedding model must match the one used to build the committed index**
> (same vector dimension). The committed `chroma_store/` was built with
> `nemotron-3.5-embed-8b`; if you change `EMBED_MODEL`, rebuild the index with
> `python build_index.py --force`.

## How it works (architecture)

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

1. **Index (once):** each lecture PDF is read page-by-page, split into
   overlapping chunks that carry their `source_file` + `page`, embedded, and
   stored in a vector database. **Pinecone** (hosted, private) is used when a
   `PINECONE_API_KEY` is set — this keeps slide content out of the public repo;
   otherwise a local **Chroma** store is used for offline development.
2. **Retrieve:** a question is embedded and matched against the store to pull
   the most relevant chunks. An optional **document-scope filter** restricts
   retrieval to chosen slides.
3. **Answer, grounded:** the chat model answers using only those chunks and
   cites them; if they don't cover the question, it says so.
4. **Route:** a **LangGraph** `StateGraph` classifies each request and dispatches
   it to the right tool (answer / summarize / quiz / translate / notes).

## Project layout

```
studymate/
├── config.py          # models, limits, theme, secrets/env
├── rate_limit.py      # throttle + exponential backoff (429) — shared
├── nvidia_client.py   # chat / embeddings / vision via NVIDIA (OpenAI SDK)
├── modes.py           # runtime mode detection + friendly errors
├── ingest/            # loader (PDF->pages), chunker, index (Pinecone/Chroma)
├── rag/               # retriever + grounded answer with citations
├── tools/             # summarize, quiz, translate (seq2seq)
├── vision/            # handwritten-notes transcribe + check
├── graph/             # LangGraph router + handler wiring
├── app.py             # Streamlit UI (sources | chat | tools)
├── build_index.py     # build the slide index (Pinecone or local Chroma)
├── data/slides/       # lecture PDFs (NOT committed — private)
└── requirements.txt
```

> **Privacy:** lecture content (`data/slides/`, any local `chroma_store/`) is
> kept out of the public repo. The slides are indexed into a **private Pinecone
> index**, so the code can be public while the content stays private.

## Setup (Windows PowerShell)

```powershell
cd "MiniProject-3\studymate"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env     # then fill in NVIDIA_API_KEY (+ PINECONE_API_KEY)
python probe_models.py     # confirm the 3 NVIDIA models are live
```

Get a free NVIDIA key at <https://build.nvidia.com/> (no GPU required).

## Vector database (private)

To keep lecture content out of the public repo, StudyMate indexes slides into a
**private Pinecone index**:

1. At <https://app.pinecone.io> create a **serverless, integrated-embedding**
   index named `studymate` with a dense string field **`chunk_text`**
   (model `llama-text-embed-v2`). Pinecone embeds the text for you.
2. Put `PINECONE_API_KEY` (and `PINECONE_INDEX=studymate`,
   `PINECONE_NAMESPACE=slides`) in `.env`. When the key is present the app uses
   Pinecone automatically; without it, it falls back to a local Chroma store.

## Build the slide index (one time)

Put your lecture PDFs in `data/slides/`, then:

```powershell
python build_index.py --force
```

This uploads the slide text to your private Pinecone index (or a local Chroma
store if no Pinecone key is set). You can also add documents at runtime via the
app's upload button.

## Run

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

- **Left:** your slide decks + upload your own PDF.
- **Center:** ask questions; answers show citations like `Decision_Trees.pdf p.4`.
  You can also type `summarize …`, `quiz me on …`, or `translate …`.
- **Right:** Summary, Quiz (interactive), 中文 translation, and Notes checker
  (upload a photo of handwritten notes).

## Deploy to Streamlit Cloud

1. Index your slides into your private Pinecone index first (`build_index.py`),
   so the content lives in Pinecone — not in the repo.
2. Push this folder to GitHub. The repo can be **public** (code only); slide
   content stays in Pinecone and is never committed.
3. On <https://share.streamlit.io>: **Create app** → pick the repo → main file
   `app.py` → **Python 3.12**.
4. **Advanced settings → Secrets**: paste the contents of
   `.streamlit/secrets.toml.example` with your real `NVIDIA_API_KEY` and
   `PINECONE_API_KEY`.
5. Deploy. No `packages.txt` needed — this project is pure pip.

## Rate limits (free tier ≈ 40 requests/min)

All NVIDIA calls go through `rate_limit.call_with_limit`: a shared **throttle**
(≥1.6s between requests) plus **exponential backoff** on HTTP 429. Embeddings are
**batched**, and the index is built **once** and reused. If you still hit a
limit, the app shows a friendly "wait a few seconds" message.

## Tests

```powershell
python -m pytest -q
```

67 tests cover rate limiting, PDF loading/chunking, the Chroma index (offline
fake embedder) incl. source scoping + document deletion, the RAG answer +
citation guard, the seq2seq tools, the vision feature, the LangGraph router,
and mode detection. No API key or network needed.

## Challenges & design decisions

- **Citations showed every retrieved source, not the ones used.** Fixed by
  parsing the `[n]` markers the model actually emits and displaying only those
  passages (falling back to the top 1-2 if the model cited none) — so a
  one-slide answer no longer lists five sources.
- **Answers mixed two different course modules.** Because similar-looking intro
  slides from different modules were retrieved together, the model blended
  them. Fixed with a **document-scope filter** (a Chroma metadata `where`
  clause surfaced as a sidebar multiselect) plus a stronger prompt that forbids
  merging unrelated modules.
- **A reasoning model returned blank answers.** Its internal "thinking" consumed
  the whole token budget, leaving no tokens for the answer. Fixed by disabling
  thinking for chat (`enable_thinking=False`) and reading `reasoning_content`
  as a fallback.
- **Free-tier rate limits (≈40 req/min).** Added a shared throttle, exponential
  backoff on HTTP 429, and batched embeddings; the index is built once and
  reused.
- **Retired models (HTTP 410).** Several default model IDs were retired between
  builds; added a `probe_models.py` check and made every model name
  configurable via env / Secrets.

## Limitations

- Answers are only as good as the slides — thin or poorly-scanned material
  yields weak answers.
- Retrieval can still surface a near-miss from another topic unless you scope
  the question to specific documents.
- Only **text** is extracted from PDFs — diagrams, charts, and figures are not
  understood, so image-heavy slides lose information.
- The free NVIDIA tier is rate-limited, so heavy or concurrent use slows down.
- Summary/quiz quality depends on the model; it's a study aid, not a substitute
  for attending the lecture.
- Handwriting recognition struggles with very messy notes.
- Citations name the source page but are not yet click-through links that open
  the PDF at that page.

## Troubleshooting

- **`ModuleNotFoundError` when running `streamlit`** — you're using the wrong
  Python. Use `.venv\Scripts\python.exe -m streamlit run app.py`.
- **Judge/answers say offline / empty index** — set `NVIDIA_API_KEY`, and if the
  index is empty run `python build_index.py`.
- **HTTP 410 from a model** — it was retired; set a live model name in `.env`.
- **Chinese shows as mojibake in a terminal** — that's just the console; the app
  renders Chinese correctly.
