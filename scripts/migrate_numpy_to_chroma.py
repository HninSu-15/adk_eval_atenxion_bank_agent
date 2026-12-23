"""Copies the persisted numpy index into the Chroma server (no re-embedding).

Reads ``<dir>/<collection>.npz`` + ``.json`` produced by the numpy backend and
pushes the same vectors into the configured Chroma backend, so retrieval results
stay identical. Run it once after switching VECTOR_BACKEND to chroma/chroma_http.

Usage:
    .\.venv\Scripts\python.exe scripts\migrate_numpy_to_chroma.py --rebuild
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bank_agent.rag.embeddings import get_embeddings  # noqa: E402
from bank_agent.rag.vector_store import collection_name  # noqa: E402
from bank_agent.rag.vector_store import create_chroma_store  # noqa: E402
from bank_agent.rag.vector_store import delete_chroma_collection  # noqa: E402
from bank_agent.rag.vector_store import uses_chroma  # noqa: E402
from bank_agent.rag.vector_store import vector_backend  # noqa: E402
from bank_agent.rag.vector_store import vector_dir  # noqa: E402

BATCH_SIZE = 64


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Delete the collection first.")
    args = parser.parse_args()

    if not uses_chroma():
        print(f"VECTOR_BACKEND={vector_backend()} - set it to chroma_http in .env first.")
        return 2

    directory = os.path.abspath(vector_dir())
    npz_path = os.path.join(directory, f"{collection_name()}.npz")
    json_path = os.path.join(directory, f"{collection_name()}.json")
    if not (os.path.exists(npz_path) and os.path.exists(json_path)):
        print(f"No numpy index found in {directory}")
        return 1

    vectors = np.load(npz_path)["vectors"]
    with open(json_path, "r", encoding="utf-8") as handle:
        documents = json.load(handle)
    if len(vectors) != len(documents):
        print(f"Mismatch: {len(vectors)} vectors vs {len(documents)} documents")
        return 1

    print(f"source         : {directory} ({len(documents)} chunks, {vectors.shape[1]} dims)")
    print(f"target backend : {vector_backend()}")

    if args.rebuild:
        delete_chroma_collection()

    store = create_chroma_store(get_embeddings())
    collection = store._collection

    for start in range(0, len(documents), BATCH_SIZE):
        stop = start + BATCH_SIZE
        collection.add(
            ids=[f"chunk-{index}" for index in range(start, min(stop, len(documents)))],
            embeddings=[vector.tolist() for vector in vectors[start:stop]],
            documents=[item["page_content"] for item in documents[start:stop]],
            metadatas=[item["metadata"] for item in documents[start:stop]],
        )
        print(f"pushed {min(stop, len(documents))}/{len(documents)}")

    print(f"chunks in collection: {collection.count()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
