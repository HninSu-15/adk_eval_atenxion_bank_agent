"""Read-only access to the persisted local knowledge base.

This module never builds or re-embeds anything: the index is created once by
``bank_agent.rag.ingestion`` and only opened here. If it is missing or empty,
retrieval reports that instead of rebuilding.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from langchain_core.documents import Document

from .embeddings import get_embeddings
from .vector_store import NumpyVectorStore
from .vector_store import collection_name
from .vector_store import create_chroma_store
from .vector_store import uses_chroma
from .vector_store import vector_backend
from .vector_store import vector_dir

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 4


def chroma_dir() -> str:
    """Returns the directory that holds the persisted index."""
    return vector_dir()


def top_k() -> int:
    """Returns how many chunks a query should retrieve (``RAG_TOP_K``)."""
    raw = os.getenv("RAG_TOP_K", "").strip()
    if not raw:
        return DEFAULT_TOP_K
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_TOP_K
    return value if value > 0 else DEFAULT_TOP_K


@lru_cache(maxsize=1)
def numpy_store() -> NumpyVectorStore:
    """Opens the numpy-backed index (loaded lazily from disk)."""
    return NumpyVectorStore(get_embeddings())


@lru_cache(maxsize=1)
def chroma_store():
    """Opens the Chroma collection (local persistent store or Docker server)."""
    return create_chroma_store(get_embeddings())


def stored_chunk_count() -> int:
    """Returns the number of stored chunks, or -1 when it cannot be read."""
    try:
        if uses_chroma():
            return int(chroma_store()._collection.count())
        return numpy_store().count()
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not read the knowledge base: %s", exc)
        return -1


def is_ready() -> bool:
    """True when the knowledge base has at least one chunk."""
    return stored_chunk_count() > 0


def retrieve(query: str, k: int | None = None) -> list[Document]:
    """Returns the most relevant chunks for a query, with their metadata."""
    text = (query or "").strip()
    if not text:
        return []
    limit = k or top_k()
    try:
        if uses_chroma():
            retriever = chroma_store().as_retriever(
                search_type="similarity", search_kwargs={"k": limit}
            )
            documents = retriever.invoke(text)
        else:
            documents = numpy_store().similarity_search(text, limit)
    except Exception as exc:
        logger.error("Retrieval failed for %r: %s", text, exc)
        return []
    logger.info("Retrieved %d chunks for %r", len(documents), text)
    return list(documents)
