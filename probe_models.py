"""Confirm which configured NVIDIA models are live (run once at setup).

Usage (venv active):
    python probe_models.py

Checks the chat, embedding, and vision models with tiny real calls and prints
whether each is LIVE. If one is retired (HTTP 410) or missing, swap it in .env.
Makes at most 3 requests, spaced by the rate limiter.
"""

import config
from nvidia_client import NvidiaClient


def main() -> None:
    client = NvidiaClient()
    print("=== StudyMate — model probe ===")
    if not client.available():
        print(f"NVIDIA client unavailable: {client.reason_unavailable()}")
        print("Set NVIDIA_API_KEY in .env, then re-run.")
        return

    # Chat
    try:
        out = client.chat("You are a test.", "Reply with the single word: ok")
        print(f"CHAT    LIVE  {config.CHAT_MODEL}  -> {out[:40]!r}")
    except Exception as e:
        print(f"CHAT    DEAD  {config.CHAT_MODEL}  -> {type(e).__name__}: {str(e)[:80]}")

    # Embeddings
    try:
        vec = client.embed_one("hello world", input_type="query")
        print(f"EMBED   LIVE  {config.EMBED_MODEL}  -> dim={len(vec)}")
    except Exception as e:
        print(f"EMBED   DEAD  {config.EMBED_MODEL}  -> {type(e).__name__}: {str(e)[:80]}")

    # Vision (tiny 1x1 PNG)
    tiny_png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
        "890000000a49444154789c6300010000050001"
        "0d0a2db40000000049454e44ae426082"
    )
    try:
        out = client.vision("Reply with: ok", tiny_png, mime="image/png", max_tokens=16)
        print(f"VISION  LIVE  {config.VISION_MODEL}  -> {out[:40]!r}")
    except Exception as e:
        print(f"VISION  DEAD  {config.VISION_MODEL}  -> {type(e).__name__}: {str(e)[:80]}")


if __name__ == "__main__":
    main()
