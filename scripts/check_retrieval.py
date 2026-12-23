"""Verify retrieval independently of the agents (RAG phase 4).

Prints what the vector store returns for a few product questions, so retrieval
can be judged before the model is involved.

Usage:
    .\.venv\Scripts\python.exe scripts\check_retrieval.py
    .\.venv\Scripts\python.exe scripts\check_retrieval.py "What fixed deposits are available?"
"""

from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bank_agent.rag import retriever  # noqa: E402

DEFAULT_QUERIES = (
    "What fixed deposits are available?",
    "What documents do I need to open an account?",
    "What is the eligibility requirement for a fixed deposit?",
)


def main() -> int:
    count = retriever.stored_chunk_count()
    print(f"Chroma dir    : {os.path.abspath(retriever.chroma_dir())}")
    print(f"Collection    : {retriever.collection_name()}")
    print(f"Stored chunks : {count}")
    print(f"Top k         : {retriever.top_k()}")

    if count <= 0:
        print()
        print("The knowledge base is empty. Build it first:")
        print("  .\\.venv\\Scripts\\python.exe -m bank_agent.rag.ingestion --rebuild --urls <URL>")
        return 1

    queries = sys.argv[1:] or list(DEFAULT_QUERIES)
    for query in queries:
        print()
        print("=" * 78)
        print(f"Q: {query}")
        documents = retriever.retrieve(query)
        print(f"Retrieved {len(documents)} chunk(s)")
        for index, document in enumerate(documents, start=1):
            metadata = document.metadata or {}
            snippet = " ".join(document.page_content.split())[:280]
            print(f"  [{index}] {metadata.get('title', '?')} | {metadata.get('source', '?')}")
            print(f"      {snippet}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
