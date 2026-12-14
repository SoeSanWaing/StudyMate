"""NVIDIA NIM client: chat, embeddings, and vision — all rate-limited.

Uses the OpenAI SDK pointed at NVIDIA's OpenAI-compatible endpoint (the same
transport that works reliably in the chess project). Every network call goes
through ``rate_limit.call_with_limit`` so the whole app shares one throttle and
one backoff policy.

If the ``openai`` package or the API key is missing, the client reports
``available() == False`` and callers fall back gracefully.
"""

from __future__ import annotations

import base64
import logging
from typing import List, Optional

import config
from rate_limit import call_with_limit

logger = logging.getLogger("studymate")

try:
    from openai import OpenAI  # type: ignore
    _HAS_OPENAI = True
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore
    _HAS_OPENAI = False


class NvidiaClient:
    """Thin wrapper over the NVIDIA endpoint for chat / embeddings / vision."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key if api_key is not None else config.NVIDIA_API_KEY
        self._client = None
        if _HAS_OPENAI and config.api_key_is_valid(self.api_key):
            try:
                self._client = OpenAI(base_url=config.NVIDIA_BASE_URL, api_key=self.api_key)
            except Exception as e:  # pragma: no cover
                logger.warning("Could not create NVIDIA client: %s", e)
                self._client = None

    # -- availability --------------------------------------------------------
    def available(self) -> bool:
        return self._client is not None

    def reason_unavailable(self) -> str:
        if not _HAS_OPENAI:
            return "openai package not installed"
        if not config.api_key_is_valid(self.api_key):
            return "NVIDIA_API_KEY not set"
        return "client unavailable"

    # -- chat ----------------------------------------------------------------
    def chat(self, system: str, user: str, *, model: Optional[str] = None,
             temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
        """Single-turn chat completion. Returns the assistant text."""
        if not self.available():
            raise RuntimeError(f"NVIDIA client unavailable: {self.reason_unavailable()}")
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        def _do():
            return self._client.chat.completions.create(
                model=model or config.CHAT_MODEL,
                messages=messages,
                temperature=config.CHAT_TEMPERATURE if temperature is None else temperature,
                max_tokens=config.CHAT_MAX_TOKENS if max_tokens is None else max_tokens,
                stream=False,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": config.CHAT_ENABLE_THINKING}
                },
            )

        resp = call_with_limit(_do)
        msg = resp.choices[0].message
        text = (getattr(msg, "content", None) or "").strip()
        # Some reasoning models put the final answer in content but, if thinking
        # is on and content is empty, fall back to reasoning_content.
        if not text:
            text = (getattr(msg, "reasoning_content", None) or "").strip()
        return text

    # -- embeddings ----------------------------------------------------------
    def embed(self, texts: List[str], *, input_type: str = "passage",
              model: Optional[str] = None) -> List[List[float]]:
        """Embed a BATCH of texts in one request (rate-limited).

        Args:
            texts: list of strings to embed.
            input_type: "passage" for documents, "query" for search queries
                (NeMo Retriever embedders are asymmetric).
        """
        if not self.available():
            raise RuntimeError(f"NVIDIA client unavailable: {self.reason_unavailable()}")

        def _do():
            return self._client.embeddings.create(
                model=model or config.EMBED_MODEL,
                input=texts,
                extra_body={"input_type": input_type, "truncate": "END"},
            )

        resp = call_with_limit(_do)
        # Preserve input order.
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]

    def embed_one(self, text: str, *, input_type: str = "query") -> List[float]:
        return self.embed([text], input_type=input_type)[0]

    # -- vision --------------------------------------------------------------
    def vision(self, prompt: str, image_bytes: bytes, *, mime: str = "image/png",
               model: Optional[str] = None, max_tokens: Optional[int] = None) -> str:
        """Ask a vision model about an image. Returns the assistant text."""
        if not self.available():
            raise RuntimeError(f"NVIDIA client unavailable: {self.reason_unavailable()}")
        b64 = base64.b64encode(image_bytes).decode("ascii")
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
        messages = [{"role": "user", "content": content}]

        def _do():
            return self._client.chat.completions.create(
                model=model or config.VISION_MODEL,
                messages=messages,
                temperature=0.2,
                max_tokens=config.CHAT_MAX_TOKENS if max_tokens is None else max_tokens,
                stream=False,
            )

        resp = call_with_limit(_do)
        return (resp.choices[0].message.content or "").strip()
