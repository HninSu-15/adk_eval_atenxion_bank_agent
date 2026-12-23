"""Model configuration shared by the Atenxion Bank ADK agents.

Both agents run on DeepSeek through ADK's LiteLLM connector
(``google.adk.models.lite_llm.LiteLlm``).

The Intent Router Agent and the Products Info Agent use different reasoning
settings, so each agent receives its own ``LiteLlm`` instance instead of
sharing one:

* Intent Router Agent -> ``reasoning_effort="low"``
* Products Info Agent -> reasoning effort not set (None)

DeepSeek rejects output limits above the model maximum, so the value from
``MAX_OUTPUT_TOKENS`` is clamped to a value the provider accepts, and
``drop_params=True`` makes LiteLLM drop any provider-unsupported parameter
instead of failing the request.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm
from google.genai import types

# ADK's own agent loader also loads ``.env``. Loading it here keeps the RAG
# scripts and ad-hoc ``python -c`` runs consistent with ``adk run`` / ``adk web``.
load_dotenv()

DEFAULT_MODEL = "deepseek/deepseek-chat"
"""LiteLLM model string for DeepSeek's chat model (supports tool calling)."""

DEFAULT_MAX_OUTPUT_TOKENS = 8192
"""``deepseek-chat`` accepts at most 8192 output tokens."""


def model_name() -> str:
    """Returns the LiteLLM model string configured through ``ADK_MODEL``."""
    return os.getenv("ADK_MODEL", "").strip() or DEFAULT_MODEL


def max_output_tokens() -> int:
    """Returns the output-token cap configured through ``MAX_OUTPUT_TOKENS``."""
    raw = os.getenv("MAX_OUTPUT_TOKENS", "").strip()
    if not raw:
        return DEFAULT_MAX_OUTPUT_TOKENS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_OUTPUT_TOKENS
    return value if value > 0 else DEFAULT_MAX_OUTPUT_TOKENS


def temperature() -> float:
    """Returns the sampling temperature (``ADK_TEMPERATURE``, default 0.0).

    Zero keeps answers reproducible, which is what evaluation needs: the same
    question and the same retrieved chunks should produce the same answer.
    """
    raw = os.getenv("ADK_TEMPERATURE", "").strip()
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def generate_content_config() -> types.GenerateContentConfig:
    """Generation config applied to both agents (token cap + temperature)."""
    return types.GenerateContentConfig(
        max_output_tokens=max_output_tokens(),
        temperature=temperature(),
    )


@lru_cache(maxsize=1)
def get_router_model() -> LiteLlm:
    """DeepSeek client for the Intent Router Agent (low reasoning effort)."""
    return LiteLlm(model=model_name(), reasoning_effort="low", drop_params=True)


@lru_cache(maxsize=1)
def get_products_model() -> LiteLlm:
    """DeepSeek client for the Products Info Agent (reasoning effort not set)."""
    return LiteLlm(model=model_name(), drop_params=True)
