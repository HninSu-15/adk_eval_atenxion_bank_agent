"""ADK tool that exposes the Atenxion Bank product knowledge base.

This module is the single entry point the Products Info Agent uses to read
product information. ``search_bank_knowledge`` is a stable contract: the agent
is written against the returned dict shape, and the local RAG pipeline
(crawler -> chunks -> local embeddings -> persistent Chroma -> retriever) sits
behind it.

Failure modes are reported as data instead of exceptions so the agent can stay
honest: ``not_ready`` (knowledge base not built yet), ``no_results`` (nothing
relevant found) and ``error`` (retrieval failed).
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

NOT_READY_MESSAGE = (
    "The Atenxion Bank product knowledge base has not been built yet, so no "
    "product information is available. Do not invent product details, rates, "
    "fees, eligibility or terms. Tell the user that this information is "
    "currently unavailable."
)

NO_RESULTS_MESSAGE = (
    "No knowledge base content matched this question. Tell the user that the "
    "information is not available in the Atenxion Bank knowledge base and do "
    "not invent an answer."
)


def _to_result(document) -> dict:
    """Converts a retrieved LangChain Document into the tool result shape."""
    metadata = getattr(document, "metadata", {}) or {}
    return {
        "content": getattr(document, "page_content", ""),
        "source": metadata.get("source", ""),
        "title": metadata.get("title", ""),
        "chunk_index": metadata.get("chunk_index"),
    }


def search_bank_knowledge(query: str) -> dict:
    """Atenxion Bank Products N Services tool.

    Searches the Atenxion Bank product knowledge base and returns the most
    relevant passages for the question. Use this tool for every question about
    Atenxion Bank products and services, including features, eligibility,
    benefits, interest rates, fees, terms and product comparisons.

    Args:
        query: The user's product question in natural language.

    Returns:
        A dict with the keys: status ("ok", "no_results", "not_ready" or
        "error"), query, results (a list of entries with content, source,
        title and chunk_index) and an optional message that explains how to
        use the result.
    """
    text = (query or "").strip()
    if not text:
        return {
            "status": "error",
            "query": query,
            "results": [],
            "message": (
                "The search query was empty. Ask the user to clarify which "
                "Atenxion Bank product they are asking about."
            ),
        }

    logger.info("search_bank_knowledge(query=%r)", text)

    # Imported lazily: the agent package must import even before the RAG
    # dependencies and the vector store exist.
    try:
        from .retriever import is_ready, retrieve
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("The RAG components could not be imported: %s", exc)
        return {
            "status": "error",
            "query": text,
            "results": [],
            "message": (
                "The knowledge base search is unavailable. Tell the user the "
                "information cannot be retrieved right now."
            ),
        }

    try:
        if not is_ready():
            return {
                "status": "not_ready",
                "query": text,
                "results": [],
                "message": NOT_READY_MESSAGE,
            }
        documents = retrieve(text)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Knowledge base search failed: %s", exc)
        return {
            "status": "error",
            "query": text,
            "results": [],
            "message": (
                "The knowledge base search failed. Tell the user the "
                "information cannot be retrieved right now."
            ),
        }

    results = [_to_result(document) for document in documents]
    if not results:
        return {
            "status": "no_results",
            "query": text,
            "results": [],
            "message": NO_RESULTS_MESSAGE,
        }

    return {"status": "ok", "query": text, "results": results}
