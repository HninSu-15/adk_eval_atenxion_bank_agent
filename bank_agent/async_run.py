"""``asyncio.run`` for the dashboard: one loop, LiteLLM's callbacks drained.

Every LiteLLM completion queues its logging/callback coroutine on a
process-global worker that is bound to the event loop running at that moment
(``litellm.litellm_core_utils.logging_worker.GLOBAL_LOGGING_WORKER``). This app
runs coroutines from synchronous code (Streamlit, scripts) with
``asyncio.run`` in several places, so every call creates a fresh loop. When the
next loop starts, LiteLLM sees "event loop changed" and drops the previous
worker together with its pending callbacks; asyncio then prints
``Task was destroyed but it is pending!`` for each dropped task.

``run_sync`` awaits LiteLLM's queued callbacks (``GLOBAL_LOGGING_WORKER.flush``)
before the loop closes, so nothing is left pending - and the noise is gone.
Callbacks enqueued *during* that shutdown are picked up by the next
``run_sync`` (``clear_queue``), so the "coroutine ... was never awaited"
warning LiteLLM raises when it rebinds its queue does not appear either.
"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, TypeVar

T = TypeVar("T")


async def _drain_litellm() -> None:
    """Waits for LiteLLM's queued logging callbacks to finish."""
    try:
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    except Exception:  # noqa: BLE001 - litellm is optional for this helper
        return
    try:
        await GLOBAL_LOGGING_WORKER.flush()
    except Exception:  # noqa: BLE001 - cleanup must never break the caller
        pass


async def _clear_litellm_leftovers() -> None:
    """Awaits callbacks an earlier (closed) loop left in LiteLLM's queue.

    LiteLLM can still enqueue a success/error callback while a loop shuts
    down, after its worker task was cancelled. The next loop's
    ``_ensure_queue()`` then drops that queue and asyncio warns
    "coroutine 'Logging.async_success_handler' was never awaited".
    ``clear_queue()`` awaits whatever is left (litellm swallows its errors).
    """
    try:
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    except Exception:  # noqa: BLE001 - litellm is optional for this helper
        return
    try:
        await GLOBAL_LOGGING_WORKER.clear_queue()
    except Exception:  # noqa: BLE001 - cleanup must never break the caller
        pass


async def _run_and_drain(awaitable: Awaitable[T]) -> T:
    """Awaits the coroutine, then drains the logging worker - even on error."""
    await _clear_litellm_leftovers()
    try:
        return await awaitable
    finally:
        await _drain_litellm()
        await _clear_litellm_leftovers()


def run_sync(awaitable: Awaitable[Any]) -> T:
    """Runs ``awaitable`` on one event loop and drains LiteLLM's callbacks."""
    return asyncio.run(_run_and_drain(awaitable))


__all__ = ["run_sync"]
