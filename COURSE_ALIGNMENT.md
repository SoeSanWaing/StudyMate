# StudyMate — Course Alignment (RAD with LLMs)

How this project applies the skills from the NVIDIA **Rapid Application
Development using Large Language Models** course. Each row links a concrete
feature in the code to the lab that taught the underlying technique.

## Feature → lab mapping

| RAD lab | Concept taught | Where it's used in StudyMate |
|--------|----------------|------------------------------|
| **02/03 LLM intake & encoders** | Embeddings; encoder tasks; zero-shot classification | `nvidia_client.embed()` turns slide text into vectors; the LangGraph **router** classifies each request into a route (answer/summarize/quiz/translate/image) — a zero-shot classification of intent |
| **04 Seq2seq (encoder–decoder / decoder-only)** | Generating a new sequence from an input: translation, summarization, Q&A | `tools/summarize.py` (summary), `tools/quiz.py` (quiz generation), `tools/translate.py` (**English→Chinese translation**), and the RAG answer itself (`rag/answer.py`) |
| **05 Multimodal** | Fusing image + text; vision models | `vision/notes.py` sends a photo of handwritten notes to a **vision model** to transcribe it and check it against the slides |
| **06 / 065 / 99 LLM servers & serving** | OpenAI-compatible endpoints; deployment | `nvidia_client.py` calls NVIDIA NIM through the OpenAI SDK at `integrate.api.nvidia.com`; the whole app deploys to Streamlit Cloud |
| **075 Content pipeline / human-in-the-loop** | Grounding + review loops | The RAG pipeline (retrieve → ground → answer) and the notes-checker's review step |
| **076 / 07 LangGraph & agentics (ReAct, routing, tools)** | Orchestrating prompts, retrieval, routing, tools | `graph/router.py` is a compiled **LangGraph `StateGraph`** (classify → dispatch) that routes to specialized tools; retrieval + tools are the "tool use" pattern |

## The core RAG idea (labs 02–03 + 07)

1. **Index once** — slide PDFs → text per page (`ingest/loader.py`) → overlapping
   chunks with citations (`ingest/chunker.py`) → **embeddings** → **Chroma**
   vector store (`ingest/index.py`). 7 decks → 228 pages → 250 chunks.
2. **Retrieve** — a question is embedded and matched against the store
   (`rag/retriever.py`), returning the top passages with `deck p.N` citations.
3. **Generate, grounded** — the chat model answers using ONLY those passages
   and cites them; if the slides don't cover it, it says so
   (`rag/answer.py`). This is the accuracy guard.

## Models used (all NVIDIA NIM, cloud, no GPU)

- **Embeddings:** `nvidia/nemotron-3.5-embed-8b` (4096-dim) — RAG retrieval
- **Chat:** `nvidia/nemotron-3.5-lightning-30b-a3b` — answers, summaries, quiz, translation
- **Vision:** `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` — handwritten notes

## Engineering practices demonstrated

- **Rate-limit handling** (`rate_limit.py`): a shared throttle + exponential
  backoff on HTTP 429, plus **batched** embeddings — respecting the free-tier
  40 requests/min limit. Directly relevant to the serving labs.
- **Graceful degradation** (`modes.py`): if the key/model/vision is
  unavailable, each feature falls back instead of crashing; the UI shows an
  honest status banner.
- **Separation of concerns:** retrieval (truth) vs. generation (phrasing);
  the LLM never fabricates — it answers from retrieved text or declines.
- **Testing:** 60 automated tests, all runnable offline (fake embedder, mocked
  clients) — no API key or network needed.

## What I deliberately did NOT use (and why)

- **Fine-tuning / training a model** — not needed; RAG grounds a pretrained
  model in the slides, which is the course's recommended pattern and avoids
  GPU training.
- **A hosted/cloud vector DB** — a local **Chroma** store is simpler, free, and
  sufficient for this corpus; it's committed so the deployed app starts
  instantly (no startup embedding cost).
- **Image generation (diffusion/SDXL)** — the course covered it, but the study
  use-case needed image *understanding* (reading handwriting), not generation.

## One-sentence summary for the assessor

> StudyMate is the RAD course assembled end to end: embeddings + Chroma
> retrieval (RAG) with citations, seq2seq summaries/quizzes/translation, a
> multimodal handwritten-notes checker, and a LangGraph router — all served
> through NVIDIA NIM and deployed on Streamlit, with rate-limit handling and
> graceful fallbacks.
