"""Central configuration for StudyMate.

Holds model names, resource/rate limits, paths, the study-friendly theme, and a
single ``_get`` helper that reads settings from the environment first and then
Streamlit secrets — so the same code runs locally (.env) and on Streamlit Cloud.

No GPU is needed: all inference is NVIDIA NIM cloud (OpenAI-compatible endpoint).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env")
load_dotenv()  # also current working dir as fallback


def _get(name: str, default=None):
    """Read a setting from the environment, falling back to Streamlit secrets."""
    val = os.environ.get(name)
    if val is not None and val != "":
        return val
    try:
        import streamlit as st  # only present in the dashboard

        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return default


# ---------------------------------------------------------------------------
# NVIDIA NIM (cloud)
# ---------------------------------------------------------------------------
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_API_KEY: Optional[str] = _get("NVIDIA_API_KEY")

# Three model roles. Confirmed live at build time; fall back if retired.
# - Embedder: NeMo Retriever QA embedding model (asymmetric query/passage).
# - Vision:   reads an uploaded image + prompt (handwritten notes).
# - Chat:     answers, summaries, quizzes, EN->ZH translation.
# Defaults below were confirmed LIVE on build.nvidia.com at build time.
EMBED_MODEL = _get("EMBED_MODEL", "nvidia/nemotron-3.5-embed-8b")
VISION_MODEL = _get("VISION_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
CHAT_MODEL = _get("CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
# Optional dedicated translation model (used by the EN->ZH tool if available).
TRANSLATE_MODEL = _get("TRANSLATE_MODEL", "nvidia/riva-translate-4b-instruct-v2")

# Generation options.
CHAT_TEMPERATURE = float(_get("CHAT_TEMPERATURE", "0.3"))
CHAT_MAX_TOKENS = int(_get("CHAT_MAX_TOKENS", "1024"))
LLM_TIMEOUT = float(_get("LLM_TIMEOUT", "45"))
# Reasoning models "think" before answering; for a study tool we want direct
# answers (thinking can eat the whole token budget and return empty content).
# Keep OFF by default; set true to see richer reasoning at the cost of speed.
CHAT_ENABLE_THINKING = str(_get("CHAT_ENABLE_THINKING", "false")).strip().lower() in (
    "1", "true", "yes", "on"
)


# ---------------------------------------------------------------------------
# Rate limiting (NVIDIA free tier ~40 requests/min)
# ---------------------------------------------------------------------------
# Minimum seconds between any two NVIDIA requests (1.5s ~ 40/min, with margin).
MIN_REQUEST_INTERVAL = float(_get("MIN_REQUEST_INTERVAL", "1.6"))
# Exponential backoff on HTTP 429 / transient errors.
MAX_RETRIES = int(_get("MAX_RETRIES", "4"))
BACKOFF_BASE_SECONDS = float(_get("BACKOFF_BASE_SECONDS", "2.0"))
# How many chunks to embed per request (the embed endpoint accepts batches).
EMBED_BATCH_SIZE = int(_get("EMBED_BATCH_SIZE", "16"))


# ---------------------------------------------------------------------------
# Retrieval / chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(_get("CHUNK_SIZE", "900"))          # characters per chunk
CHUNK_OVERLAP = int(_get("CHUNK_OVERLAP", "150"))    # overlap between chunks
TOP_K = int(_get("TOP_K", "5"))                      # passages retrieved per query


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = _PROJECT_ROOT / "data" / "slides"
CHROMA_DIR = Path(_get("CHROMA_DIR", str(_PROJECT_ROOT / "chroma_store")))
COLLECTION_NAME = _get("COLLECTION_NAME", "studymate")

# ---------------------------------------------------------------------------
# Vector backend: "pinecone" (hosted, private — keeps content out of the repo)
# or "chroma" (local file store). Defaults to Pinecone when a key is present,
# else falls back to local Chroma so tests/dev still work offline.
# ---------------------------------------------------------------------------
PINECONE_API_KEY: Optional[str] = _get("PINECONE_API_KEY")
PINECONE_INDEX = _get("PINECONE_INDEX", "studymate")
# Integrated-embedding index: Pinecone embeds text server-side with its hosted
# model (e.g. llama-text-embed-v2), so we don't set a dimension here. A
# non-empty namespace is REQUIRED by the integrated records API.
PINECONE_NAMESPACE = _get("PINECONE_NAMESPACE", "slides")

_backend = _get("VECTOR_BACKEND")  # explicit override if set
if _backend:
    VECTOR_BACKEND = str(_backend).strip().lower()
elif PINECONE_API_KEY:
    VECTOR_BACKEND = "pinecone"
else:
    VECTOR_BACKEND = "chroma"

# Uploads kept small so the free tier stays responsive.
MAX_UPLOAD_MB = int(_get("MAX_UPLOAD_MB", "10"))
MAX_IMAGE_PX = int(_get("MAX_IMAGE_PX", "1024"))     # longest side, resized down


# ---------------------------------------------------------------------------
# Study-friendly theme (calming green + blue, off-white base, amber highlight)
# ---------------------------------------------------------------------------
# Premium AI-SaaS palette (indigo primary, slate text, soft off-white base).
THEME = {
    "primary": "#4f46e5",       # sophisticated indigo
    "primary_soft": "#eef2ff",  # indigo tint for surfaces/hover
    "secondary": "#2563eb",     # supporting blue
    "background": "#f8fafc",    # soft off-white
    "surface": "#ffffff",
    "accent": "#6366f1",
    "success": "#10b981",       # soft emerald
    "text": "#1e293b",          # dark slate
    "text_muted": "#64748b",    # muted slate
    "border": "#e2e8f0",        # light gray
}


def api_key_is_valid(api_key: Optional[str] = None) -> bool:
    key = api_key if api_key is not None else NVIDIA_API_KEY
    return isinstance(key, str) and key.strip() != ""
