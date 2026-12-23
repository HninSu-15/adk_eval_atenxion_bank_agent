"""Web crawler that turns Atenxion Bank web pages into LangChain Documents.

Phase 1 of the RAG pipeline: URLs -> Documents. Every Document keeps its
source URL and page title in ``metadata`` so answers can cite a page.

Usage (verify crawling independently, before any chunking):
    .\.venv\Scripts\python.exe -m bank_agent.rag.crawler --urls https://example.com/a,https://example.com/b
    .\.venv\Scripts\python.exe -m bank_agent.rag.crawler --urls-file sources.txt --out data\raw_documents.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from typing import Iterable, Sequence
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 20
DEFAULT_DELAY_SECONDS = 0.5
MIN_TEXT_LENGTH = 80
USER_AGENT = "AtenxionBankRag/0.1 (local evaluation prototype)"

_REMOVED_TAGS = (
    "script",
    "style",
    "noscript",
    "iframe",
    "svg",
    "form",
    "nav",
    "footer",
    "header",
    "aside",
)
_BLOCK_TAGS = (
    "p",
    "li",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "tr",
    "br",
    "div",
    "section",
    "article",
)


def _clean_text(raw: str) -> str:
    lines = [line.strip() for line in raw.splitlines()]
    text = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", text)


def extract_document(html: str, url: str) -> Document | None:
    """Converts one HTML page into a Document, or None when it has no real text."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(_REMOVED_TAGS):
        tag.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    if not title:
        heading = soup.find("h1")
        title = heading.get_text(strip=True) if heading else url

    for tag in soup(_BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")

    text = _clean_text(soup.get_text())
    if len(text) < MIN_TEXT_LENGTH:
        logger.warning("Skipping %s: only %d chars of text", url, len(text))
        return None

    return Document(
        page_content=text,
        metadata={
            "source": url,
            "title": title,
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )


def same_domain_links(html: str, base_url: str) -> list[str]:
    """Returns same-domain links found on a page, without fragments."""
    soup = BeautifulSoup(html, "lxml")
    domain = urlparse(base_url).netloc
    found: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = urljoin(base_url, anchor["href"])
        href, _ = urldefrag(href)
        parsed = urlparse(href)
        if parsed.scheme not in ("http", "https"):
            continue
        if parsed.netloc != domain:
            continue
        if href not in found:
            found.append(href)
    return found


def fetch(url: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> str | None:
    """Downloads a page and returns its HTML, or None on a handled error."""
    try:
        response = requests.get(
            url, timeout=timeout, headers={"User-Agent": USER_AGENT}
        )
        response.raise_for_status()
        if "html" not in response.headers.get("Content-Type", "").lower():
            logger.warning("Skipping %s: content-type %s", url, response.headers.get("Content-Type"))
            return None
        response.encoding = response.apparent_encoding or response.encoding
        return response.text
    except requests.RequestException as exc:
        logger.error("Failed to fetch %s: %s", url, exc)
        return None


def crawl(
    urls: Sequence[str],
    max_pages: int = 25,
    follow_links: bool = False,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
) -> list[Document]:
    """Crawls the given URLs (and optionally their same-domain links)."""
    queue: list[str] = [u.strip() for u in urls if u and u.strip()]
    seen: set[str] = set()
    documents: list[Document] = []

    while queue and len(seen) < max_pages:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)

        html = fetch(url)
        if html is None:
            continue

        document = extract_document(html, url)
        if document is not None:
            documents.append(document)
            logger.info("Crawled %s (%d chars)", url, len(document.page_content))

        if follow_links:
            for link in same_domain_links(html, url):
                if link not in seen and link not in queue:
                    queue.append(link)

        if queue:
            time.sleep(max(delay_seconds, 0.0))

    logger.info(
        "Crawled %d pages from %d requested URLs", len(documents), len(seen)
    )
    return documents


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crawl Atenxion Bank pages into LangChain Documents.")
    parser.add_argument("--urls", default="", help="Comma separated URLs, or BANK_SOURCE_URLS.")
    parser.add_argument("--urls-file", default="", help="File with one URL per line.")
    parser.add_argument("--max-pages", type=int, default=int(os.getenv("MAX_CRAWL_PAGES", "25")))
    parser.add_argument("--follow-links", action="store_true", help="Also crawl same-domain links.")
    parser.add_argument("--out", default="", help="Write the crawled documents to this JSON file.")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)

    urls: list[str] = []
    if args.urls_file:
        with open(args.urls_file, "r", encoding="utf-8") as handle:
            urls.extend(line.strip() for line in handle if line.strip())
    if args.urls:
        urls.extend(part.strip() for part in args.urls.split(",") if part.strip())
    if not urls:
        env_urls = os.getenv("BANK_SOURCE_URLS", "")
        urls.extend(part.strip() for part in env_urls.split(",") if part.strip())
    if not urls:
        print("No URLs provided. Use --urls, --urls-file or set BANK_SOURCE_URLS in .env.")
        return 2

    documents = crawl(urls, max_pages=args.max_pages, follow_links=args.follow_links)
    print(f"Documents crawled: {len(documents)}")
    for document in documents:
        print(f"  - {document.metadata.get('title')}  ({len(document.page_content)} chars)  {document.metadata.get('source')}")

    if args.out and documents:
        payload = [
            {"page_content": d.page_content, "metadata": d.metadata} for d in documents
        ]
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"Wrote {len(payload)} documents to {args.out}")

    return 0 if documents else 1


if __name__ == "__main__":
    sys.exit(main())
