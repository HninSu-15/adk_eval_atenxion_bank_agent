"""Split crawled pages into chunks and store them in the local knowledge base.

Documents -> chunks -> local embeddings -> persistent index. The index is
written once from this module; the agent never rebuilds it at start-up
(``retriever.py`` only reads it).

The storage backend is chosen with ``VECTOR_BACKEND`` (``numpy`` by default,
``chroma`` for persistent local Chroma).

Usage:
    .\.venv\Scripts\python.exe -m bank_agent.rag.ingestion --from-json data\raw_documents.json --rebuild
    .\.venv\Scripts\python.exe -m bank_agent.rag.ingestion --rebuild --urls https://example.com/fd
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Iterable, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .crawler import crawl
from .embeddings import get_embeddings
from .vector_store import NumpyVectorStore
from .vector_store import collection_name
from .vector_store import create_chroma_store
from .vector_store import delete_chroma_collection
from .vector_store import uses_chroma
from .vector_store import vector_backend
from .vector_store import vector_dir

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_BATCH_SIZE = 64


def chroma_dir() -> str:
    """Returns the directory that holds the persisted index."""
    return vector_dir()


def open_store():
    """Opens (creating if needed) the configured store."""
    if uses_chroma():
        return create_chroma_store(get_embeddings())
    return NumpyVectorStore(get_embeddings())


def reset_store() -> None:
    """Drops any previously stored chunks so --rebuild starts clean."""
    if uses_chroma():
        delete_chroma_collection()
        return
    NumpyVectorStore(get_embeddings()).reset()
    logger.info("Cleared the numpy index in %s", os.path.abspath(vector_dir()))


def collection_count(store) -> int:
    """Returns the number of stored chunks, or -1 when it cannot be read."""
    try:
        if isinstance(store, NumpyVectorStore):
            return store.count()
        return int(store._collection.count())
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not count chunks: %s", exc)
        return -1


def split_documents(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Splits documents into overlapping chunks, keeping the source metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(list(documents))
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
    return chunks


def ingest(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    rebuild: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[int, int]:
    """Chunks the documents and stores them; returns (pages, chunks) written."""
    if rebuild:
        reset_store()

    chunks = split_documents(documents, chunk_size, chunk_overlap)
    if not chunks:
        return (len(documents), 0)

    store = open_store()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        store.add_documents(batch)
        logger.info("Stored chunks %d-%d of %d", start, start + len(batch), len(chunks))

    if isinstance(store, NumpyVectorStore):
        store.save()
    return (len(documents), len(chunks))


def documents_from_json(path: str) -> list[Document]:
    """Loads documents previously dumped by ``bank_agent.rag.crawler --out``."""
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return [
        Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
        for item in payload
    ]


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the local bank knowledge base.")
    parser.add_argument("--urls", default="", help="Comma separated URLs, or BANK_SOURCE_URLS.")
    parser.add_argument("--urls-file", default="", help="File with one URL per line.")
    parser.add_argument("--from-json", default="", help="Load crawled documents from this JSON file.")
    parser.add_argument("--rebuild", action="store_true", help="Clear the index before ingesting.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--max-pages", type=int, default=int(os.getenv("MAX_CRAWL_PAGES", "25")))
    parser.add_argument("--follow-links", action="store_true", help="Also crawl same-domain links.")
    return parser.parse_args(list(argv) if argv is not None else None)


def _collect_urls(args: argparse.Namespace) -> list[str]:
    urls: list[str] = []
    if args.urls_file:
        with open(args.urls_file, "r", encoding="utf-8") as handle:
            urls.extend(line.strip() for line in handle if line.strip())
    if args.urls:
        urls.extend(part.strip() for part in args.urls.split(",") if part.strip())
    if not urls and not args.from_json:
        env_urls = os.getenv("BANK_SOURCE_URLS", "")
        urls.extend(part.strip() for part in env_urls.split(",") if part.strip())
    return urls


def main(argv: Iterable[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)

    urls = _collect_urls(args)
    if args.from_json:
        documents = documents_from_json(args.from_json)
        logger.info("Loaded %d documents from %s", len(documents), args.from_json)
    elif urls:
        documents = crawl(urls, max_pages=args.max_pages, follow_links=args.follow_links)
    else:
        print("No documents. Use --from-json, --urls, --urls-file or set BANK_SOURCE_URLS in .env.")
        return 2

    if not documents:
        print("No documents were crawled, nothing was stored.")
        return 1

    pages, chunks = ingest(
        documents,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        rebuild=args.rebuild,
    )
    total = collection_count(open_store())
    print(f"Backend        : {vector_backend()}")
    print(f"Pages ingested : {pages}")
    print(f"Chunks written : {chunks}")
    print(f"Chunks in store: {total}")
    print(f"Index dir      : {os.path.abspath(vector_dir())}")
    print(f"Collection     : {collection_name()}")
    return 0 if chunks else 1


if __name__ == "__main__":
    sys.exit(main())
