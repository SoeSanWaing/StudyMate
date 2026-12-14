"""Build the persisted Chroma index from the bundled slide PDFs (run once).

Usage (venv active, NVIDIA_API_KEY set):
    python build_index.py          # build if missing
    python build_index.py --force  # rebuild from scratch

This creates chroma_store/ which is COMMITTED to the repo (Option A) so the
deployed app loads instantly without embedding on startup.
"""

import argparse

import config
from ingest.index import VectorStore
from nvidia_client import NvidiaClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the StudyMate slide index")
    parser.add_argument("--force", action="store_true", help="Rebuild even if present")
    args = parser.parse_args()

    client = NvidiaClient()
    if not client.available():
        print(f"Cannot build index: {client.reason_unavailable()}")
        print("Set NVIDIA_API_KEY in .env and retry.")
        return

    store = VectorStore(embedder=client)
    print(f"Index dir: {store.persist_dir}  (currently {store.count()} chunks)")
    added = store.build_from_dir(config.DATA_DIR, force=args.force)
    print(f"Added {added} chunks. Total now: {store.count()}")


if __name__ == "__main__":
    main()
