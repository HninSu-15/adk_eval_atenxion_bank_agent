"""Verify the local embedding model that the RAG pipeline depends on.

Downloads the model on first run, then sanity-checks that a query about fixed
deposits is closer to a fixed deposit passage than to a loan passage.

Usage:
    .\.venv\Scripts\python.exe scripts\check_embeddings.py
"""

from __future__ import annotations

import math
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bank_agent.rag.embeddings import embedding_model_name, get_embeddings  # noqa: E402


def cosine(a: list[float], b: list[float]) -> float:
    numerator = sum(x * y for x, y in zip(a, b))
    denominator = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return numerator / denominator if denominator else 0.0


def main() -> int:
    print(f"Embedding model : {embedding_model_name()}")
    embedder = get_embeddings()

    passages = [
        "The Atenxion Bank 12-month Singapore Dollar fixed deposit pays 3.20% per annum, minimum SGD 10,000.",
        "Housing loan eligibility requires a minimum annual income and a completed property valuation.",
    ]
    vectors = embedder.embed_documents(passages)
    print(f"Vectors         : {len(vectors)} x {len(vectors[0])} dimensions")

    query_vector = embedder.embed_query("What is the interest rate for a fixed deposit?")
    print(f"Query vector    : {len(query_vector)} dimensions")
    print(f"Similarity FD   : {cosine(query_vector, vectors[0]):.4f}  (should be higher)")
    print(f"Similarity loan : {cosine(query_vector, vectors[1]):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
