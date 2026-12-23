"""Local embedding model shared by ingestion and retrieval.

Both sides of the RAG pipeline must embed text with the *same* model, so the
model name lives in one place (``EMBEDDING_MODEL`` in ``.env``) and both
modules obtain the embedder from here.

Backends (``EMBEDDING_BACKEND``):

* ``model2vec`` (default) - static embeddings computed with numpy. No torch, no
  ONNX Runtime, no native DLLs.
* ``fastembed``  - ONNX Runtime backend. Only usable when ONNX Runtime can load
  on the machine: this machine has an older onnxruntime.dll in
  C:/Windows/System32 that makes ``import onnxruntime`` fail with an access
  violation, so model2vec is the default here.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "minishlab/potion-base-8M"
DEFAULT_EMBEDDING_BACKEND = "model2vec"


def embedding_model_name() -> str:
    """Returns the local embedding model configured for the project."""
    return os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL


def embedding_backend() -> str:
    """Returns the embedding backend configured for the project."""
    backend = os.getenv("EMBEDDING_BACKEND", "").strip() or DEFAULT_EMBEDDING_BACKEND
    return backend.lower()


def ensure_ssl_cert_file() -> None:
    """Repairs a broken ``SSL_CERT_FILE`` before downloading a model.

    Conda exports ``SSL_CERT_FILE`` pointing at a bundle that may not exist.
    httpx/ssl treat that as a hard error, so fall back to the certifi bundle
    when the configured path is missing.
    """
    current = os.getenv("SSL_CERT_FILE", "")
    if current and os.path.exists(current):
        return
    try:
        import certifi

        os.environ["SSL_CERT_FILE"] = certifi.where()
        logger.info("SSL_CERT_FILE repaired to %s", os.environ["SSL_CERT_FILE"])
    except Exception:  # pragma: no cover - defensive
        os.environ.pop("SSL_CERT_FILE", None)


def resolve_model_path(model_name: str) -> str:
    """Returns a local directory for the model when it is already cached.

    huggingface_hub can block for a long time on this machine even in offline
    mode, so an existing snapshot directory is used directly. The hub is only
    used as a fallback when the model is not cached yet.
    """
    if os.path.isdir(model_name):
        return model_name
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    snapshots = cache_root / ("models--" + model_name.replace("/", "--")) / "snapshots"
    if snapshots.is_dir():
        for candidate in sorted(snapshots.iterdir(), reverse=True):
            config = candidate / "config.json"
            weights = candidate / "model.safetensors"
            if config.is_file() and weights.is_file():
                return str(candidate)
    return model_name


class Model2VecEmbeddings(Embeddings):
    """LangChain Embeddings backed by a Model2Vec static embedding model."""

    def __init__(self, model_name: str) -> None:
        from model2vec import StaticModel

        self.model_name = model_name
        self.model_path = resolve_model_path(model_name)
        self._model = StaticModel.from_pretrained(self.model_path)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode([str(text) for text in texts])
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_documents([text])
        return vectors[0] if vectors else []


class FastEmbedEmbeddings(Embeddings):
    """LangChain Embeddings backed by FastEmbed (needs a working ONNX Runtime)."""

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.embed(list(texts))
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_documents([text])
        return vectors[0] if vectors else []


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Returns the cached local embedder (downloads the model on first use)."""
    ensure_ssl_cert_file()
    model_name = embedding_model_name()
    backend = embedding_backend()
    logger.info("Loading embedding backend=%s model=%s", backend, model_name)
    if backend == "fastembed":
        return FastEmbedEmbeddings(model_name)
    if backend != "model2vec":
        raise ValueError(
            f"Unsupported EMBEDDING_BACKEND '{backend}'. Use 'model2vec' or 'fastembed'."
        )
    return Model2VecEmbeddings(model_name)
