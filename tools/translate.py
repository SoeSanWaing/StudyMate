"""Translate English study text to Simplified Chinese (seq2seq).

Machine translation is the canonical seq2seq task from the RAD course: an input
sequence in one language becomes a new sequence in another. We translate the
app's English answers/summaries to Chinese so the material is accessible to
Chinese-speaking students.

Primary path: the chat model (reliable, one model to manage). Optional: a
dedicated NVIDIA translation model via ``config.TRANSLATE_MODEL`` if set and
desired. Both go through the shared rate limiter inside ``client.chat``.
"""

from __future__ import annotations

from typing import Optional

import config

_SYSTEM = (
    "You are a professional English-to-Chinese translator. Translate the user's "
    "text into natural, fluent Simplified Chinese. Preserve technical meaning "
    "and keep any citation markers like [1] unchanged. Output ONLY the Chinese "
    "translation, with no explanations or pinyin."
)


def translate_to_chinese(text: str, *, client=None, use_dedicated: bool = False) -> dict:
    """Return {'translation': str, 'used_fallback': bool}.

    Args:
        text: English text to translate.
        client: an NvidiaClient.
        use_dedicated: if True and a TRANSLATE_MODEL is configured, use it;
            otherwise use the general chat model.
    """
    text = (text or "").strip()
    if not text:
        return {"translation": "", "used_fallback": False}

    if client is None or not getattr(client, "available", lambda: False)():
        return {"translation": "(Translation needs an available NVIDIA model.)",
                "used_fallback": True}

    model = config.TRANSLATE_MODEL if (use_dedicated and config.TRANSLATE_MODEL) else None
    try:
        out = client.chat(_SYSTEM, text, model=model, temperature=0.2)
    except Exception:
        # Retry once on the default chat model if the dedicated one failed.
        if model is not None:
            try:
                out = client.chat(_SYSTEM, text)
            except Exception:
                return {"translation": "(Translation failed.)", "used_fallback": True}
        else:
            return {"translation": "(Translation failed.)", "used_fallback": True}
    return {"translation": out or "", "used_fallback": False}
