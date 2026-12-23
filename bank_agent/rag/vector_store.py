"""Persistent vector stores used behind the RAG tool.

Two backends are available (``VECTOR_BACKEND``):

* ``numpy``  - default. Cosine similarity over a normalized matrix persisted as
  ``vectors.npz`` + ``documents.json``. Pure numpy, so it has no native code to
  crash or hang.
* ``chroma`` - persistent local Chroma through ``langchain_chroma``.

Both expose the same small API (``add_documents``, ``count``,
``similarity_search``, ``reset``) so ingestion and retrieval stay identical.
Chroma is the original design, but its native write path crashes on this
machine (access violation inside the extension module), so numpy is the
default here.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Sequence

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

DEFAULT_BACKEND = "numpy"


def vector_backend() -> str:
    """Returns the configured storage backend."""
    backend = os.getenv("VECTOR_BACKEND", "").strip() or DEFAULT_BACKEND
    return backend.lower()


def vector_dir() -> str:
    """Returns the directory that holds the persisted index."""
    return os.getenv("VECTOR_DIR", "").strip() or os.getenv("CHROMA_DIR", "./data/chroma")


def collection_name() -> str:
    """Returns the logical collection name."""
    return os.getenv("CHROMA_COLLECTION", "bank_products")


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


class NumpyVectorStore:
    """Cosine-similarity store persisted to ``<dir>/<collection>.npz|json``."""

    def __init__(self, embeddings: Embeddings, directory: str | None = None, collection: str | None = None) -> None:
        self.embeddings = embeddings
        self.directory = os.path.abspath(directory or vector_dir())
        self.collection = collection or collection_name()
        self._vectors: np.ndarray | None = None
        self._documents: list[dict] = []
        self._loaded = False

    @property
    def vectors_path(self) -> str:
        return os.path.join(self.directory, f"{self.collection}.npz")

    @property
    def documents_path(self) -> str:
        return os.path.join(self.directory, f"{self.collection}.json")

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not (os.path.exists(self.vectors_path) and os.path.exists(self.documents_path)):
            return
        try:
            self._vectors = np.load(self.vectors_path)["vectors"]
            with open(self.documents_path, "r", encoding="utf-8") as handle:
                self._documents = json.load(handle)
            logger.info("Loaded %d vectors from %s", len(self._documents), self.directory)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Could not load the numpy index: %s", exc)
            self._vectors = None
            self._documents = []

    def reset(self) -> None:
        for path in (self.vectors_path, self.documents_path):
            if os.path.exists(path):
                os.remove(path)
        self._vectors = None
        self._documents = []
        self._loaded = True

    def add_documents(self, documents: Sequence[Document]) -> int:
        self.load()
        if not documents:
            return 0
        texts = [document.page_content for document in documents]
        vectors = np.asarray(self.embeddings.embed_documents(texts), dtype=np.float32)
        vectors = _normalise(vectors)
        if self._vectors is None:
            self._vectors = vectors
        else:
            self._vectors = np.vstack([self._vectors, vectors])
        self._documents.extend(
            {"page_content": d.page_content, "metadata": d.metadata} for d in documents
        )
        return len(documents)

    def save(self) -> None:
        if self._vectors is None:
            return
        os.makedirs(self.directory, exist_ok=True)
        np.savez_compressed(self.vectors_path, vectors=self._vectors)
        with open(self.documents_path, "w", encoding="utf-8") as handle:
            json.dump(self._documents, handle, ensure_ascii=False)
        logger.info("Saved %d vectors to %s", len(self._documents), self.directory)

    def count(self) -> int:
        self.load()
        return len(self._documents)

    def similarity_search(self, query: str, k: int) -> list[Document]:
        self.load()
        if self._vectors is None or not self._documents:
            return []
        query_vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        norm = np.linalg.norm(query_vector)
        if norm == 0.0:
            return []
        scores = self._vectors @ (query_vector / norm)
        top = np.argsort(scores)[::-1][: max(1, k)]
        return [
            Document(
                page_content=self._documents[index]["page_content"],
                metadata=dict(self._documents[index]["metadata"]),
            )
            for index in top
            if self._documents[index]
        ]

def chroma_host() -> str:
    """Returns the Chroma server host (``CHROMA_HOST``)."""
    return os.getenv("CHROMA_HOST", "").strip() or "127.0.0.1"


def chroma_port() -> int:
    """Returns the Chroma server port (``CHROMA_PORT``, default 8010)."""
    raw = os.getenv("CHROMA_PORT", "").strip()
    if not raw:
        return 8010
    try:
        return int(raw)
    except ValueError:
        return 8010


def _chroma_client():
    """Builds a Chroma client for the configured backend (local or server)."""
    from .embeddings import ensure_ssl_cert_file

    ensure_ssl_cert_file()
    import chromadb
    from chromadb.config import Settings

    settings = Settings(anonymized_telemetry=False)
    if vector_backend() == "chroma_http":
        return chromadb.HttpClient(
            host=chroma_host(), port=chroma_port(), settings=settings
        )
    directory = os.path.abspath(vector_dir())
    os.makedirs(directory, exist_ok=True)
    return chromadb.PersistentClient(path=directory, settings=settings)


def create_chroma_store(embeddings: Embeddings):
    """Returns a LangChain Chroma store for the configured Chroma backend."""
    from langchain_chroma import Chroma

    client = _chroma_client()
    logger.info(
        "Chroma backend=%s target=%s collection=%s",
        vector_backend(),
        f"{chroma_host()}:{chroma_port()}" if vector_backend() == "chroma_http" else vector_dir(),
        collection_name(),
    )
    return Chroma(
        client=client,
        collection_name=collection_name(),
        embedding_function=embeddings,
    )


def delete_chroma_collection() -> None:
    """Deletes the configured collection if it exists."""
    client = _chroma_client()
    try:
        client.delete_collection(collection_name())
        logger.info("Deleted existing collection %s", collection_name())
    except Exception:
        logger.info("No existing collection %s to delete", collection_name())

CHROMA_BACKENDS = ("chroma", "chroma_http")


def uses_chroma() -> bool:
    """True when a Chroma backend (local persistent or server) is selected."""
    return vector_backend() in CHROMA_BACKENDS
