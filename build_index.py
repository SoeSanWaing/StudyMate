"""Build the slide index from the PDFs in data/slides/ (run once).

Usage (venv active, keys in .env):
    python build_index.py          # build if empty
    python build_index.py --force  # rebuild from scratch

Backend is chosen by config: Pinecone (hosted, private) when PINECONE_API_KEY is
set, otherwise a local Chroma store. Slide content goes into the index, not the
repo — so the code can be public while the content stays private.
"""

import argparse

import config
from ingest.index import make_vectorstore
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

    print(f"Vector backend: {config.VECTOR_BACKEND}")
    store = make_vectorstore(client)
    # Describe the target without assuming a backend-specific attribute.
    where = getattr(store, "persist_dir", None) or getattr(store, "index_name", "?")
    print(f"Index target: {where}  (currently {store.count()} chunks)")

    added = store.build_from_dir(config.DATA_DIR, force=args.force)
    print(f"Added {added} chunks. Total now: {store.count()}")


if __name__ == "__main__":
    main()
