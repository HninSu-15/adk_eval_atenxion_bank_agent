"""Checks the token accounting of an optimization run without any LLM call.

    python scripts/check_token_usage.py

What it proves:
1. ``UsageTracker`` sums ``usage_metadata`` into total / by phase / by model,
2. the ``generate_content_async`` wrapper counts one call once (the last
   non-null usage of the streamed responses) and passes responses through,
3. ``track_usage()`` installs the wrappers on the ADK model classes and on
   both GEPA optimizers' ``generate_reflection_response`` (reflect phase),
4. ``optimized/metrics.json`` + archives expose a ``tokens`` block (older
   archives without it are tolerated), and the caption formats it,
5. the Optimize comparison view renders the "tokens used" metric,
6. ``async_run.run_sync`` drains LiteLLM's logging worker before the loop
   closes, so no "Task was destroyed but it is pending!" is printed,
7. a Streamlit-style module reload of ``usage`` still drives the wrapper that
   was installed before the reload (shared state, not module globals),
8. callbacks an earlier loop left in LiteLLM's logging queue are awaited by
   the next ``run_sync`` (no "coroutine ... was never awaited").
"""

from __future__ import annotations

import asyncio
import os
import py_compile
import sys
import types

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    print(("PASS: " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def _usage(prompt: int, candidates: int, thoughts: int = 0, total: int | None = None):
    """A stand-in for ``types.GenerateContentResponseUsageMetadata``."""
    return types.SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
        total_token_count=(
            total if total is not None else prompt + candidates + thoughts
        ),
    )


class _FakeResponse:
    def __init__(self, usage=None):
        self.usage_metadata = usage


class _FakeRequest:
    def __init__(self, model):
        self.model = model


class _FakeModel:
    """Two chunks without usage then two carrying the same final usage."""

    model = "fake/model"

    async def generate_content_async(self, llm_request, stream=False):
        yield _FakeResponse()
        yield _FakeResponse(_usage(11, 4))
        yield _FakeResponse(_usage(11, 4))
        yield _FakeResponse()


class _FirstUsageModel:
    """One response carrying usage, then a second the consumer never reads."""

    model = "judge/model"

    async def generate_content_async(self, llm_request, stream=False):
        yield _FakeResponse(_usage(30, 5))
        yield _FakeResponse(_usage(30, 5))


def check_tracker() -> None:
    from bank_agent.optimize.usage import REFLECT_PHASE, UsageTracker, phase

    tracker = UsageTracker()
    tracker.record("openai/gpt-6-luna", _usage(100, 20))
    with phase(REFLECT_PHASE):
        tracker.record("openai/gpt-6-luna", _usage(50, 10, 5))
    tracker.record("deepseek/deepseek-chat", _usage(30, 5))

    data = tracker.as_dict()
    check(data["prompt"] == 180, "prompt tokens are summed (180)")
    check(data["candidates"] == 35, "output tokens are summed (35)")
    check(data["thoughts"] == 5, "thought tokens are summed (5)")
    check(data["total"] == 220, "total tokens are summed (220)")
    check(data["calls"] == 3, "one call per record (3)")
    check(data["max_prompt"] == 100, "the largest single prompt is kept (100)")
    check(
        data["by_phase"].get("evaluate", {}).get("total") == 155
        and data["by_phase"].get("reflect", {}).get("total") == 65,
        "usage is split by phase (evaluate 155 / reflect 65)",
    )
    check(
        data["by_model"].get("openai/gpt-6-luna", {}).get("total") == 185
        and data["by_model"].get("deepseek/deepseek-chat", {}).get("total") == 35,
        "usage is split by model",
    )


def check_wrapper() -> None:
    from bank_agent.optimize import usage as token_usage

    token_usage._wrap_generate_content(_FakeModel)

    async def _consume(model, request):
        seen = []
        async for response in model.generate_content_async(request):
            seen.append(response)
        return seen

    model = _FakeModel()
    with token_usage.track_usage() as tracker:
        seen = asyncio.run(_consume(model, _FakeRequest("fake/model")))
    data = tracker.as_dict()
    check(len(seen) == 4, "the wrapper yields every response unchanged")
    check(
        data["total"] == 15 and data["calls"] == 1,
        "a streamed call is counted once, from its first non-null usage",
    )
    check(
        data["by_model"].get("fake/model", {}).get("total") == 15,
        "usage is attributed to the request's model",
    )

    asyncio.run(_consume(model, _FakeRequest("fake/model")))
    check(
        tracker.as_dict()["calls"] == 1,
        "calls outside a tracked block are ignored",
    )


def check_early_closed_generator() -> None:
    """Judge/reflection consumers take one response and close the stream."""
    from bank_agent.optimize import usage as token_usage

    token_usage._wrap_generate_content(_FirstUsageModel)

    async def _first_only(model):
        stream = model.generate_content_async(_FakeRequest("judge/model"))
        first = await stream.__anext__()
        await stream.aclose()  # what Aclosing(...) does inside ADK
        return first

    with token_usage.track_usage() as tracker:
        asyncio.run(_first_only(_FirstUsageModel()))

    data = tracker.as_dict()
    check(
        data["calls"] == 1 and data["total"] == 35,
        "a call closed after its first response is still counted (35)",
    )

    token_usage._wrap_generate_content(_FirstUsageModel)
    module = types.SimpleNamespace()

    async def _original(*, model):
        await _first_only(model)

    module.generate_reflection_response = _original
    token_usage._wrap_reflection(module)

    async def _run():
        await module.generate_reflection_response(model=_FirstUsageModel())

    with token_usage.track_usage() as tracker:
        asyncio.run(_run())

    data = tracker.as_dict()
    check(
        data["by_phase"].get("reflect", {}).get("total") == 35,
        "an early-closed reflection call is counted as reflect",
    )


def check_phase_attribution() -> None:
    from bank_agent.optimize import usage as token_usage

    module = types.SimpleNamespace()

    async def _original(*, model):
        async for _ in model.generate_content_async(_FakeRequest("reflect/model")):
            pass

    module.generate_reflection_response = _original
    token_usage._wrap_reflection(module)
    token_usage._wrap_generate_content(_FakeModel)

    async def _run():
        async for _ in _FakeModel().generate_content_async(
            _FakeRequest("agent/model")
        ):
            pass
        await module.generate_reflection_response(model=_FakeModel())

    with token_usage.track_usage() as tracker:
        asyncio.run(_run())

    data = tracker.as_dict()
    check(
        data["by_phase"].get("evaluate", {}).get("total") == 15
        and data["by_phase"].get("reflect", {}).get("total") == 15,
        "a wrapped reflection call is attributed to the reflect phase",
    )


def check_install() -> None:
    from bank_agent.optimize import usage as token_usage

    with token_usage.track_usage():
        pass

    from bank_agent.optimize.usage import _GEPA_OPTIMIZER_MODULES

    for name in _GEPA_OPTIMIZER_MODULES:
        module = sys.modules.get(name)
        function = getattr(module, "generate_reflection_response", None)
        check(
            bool(getattr(function, "_ram_usage_wrapped", False)),
            f"{name.rsplit('.', 1)[-1]}.generate_reflection_response is wrapped",
        )

    from google.adk.models.google_llm import Gemini
    from google.adk.models.lite_llm import LiteLlm

    for cls in (LiteLlm, Gemini):
        check(
            bool(getattr(cls.generate_content_async, "_ram_usage_wrapped", False)),
            f"{cls.__name__}.generate_content_async is wrapped",
        )

    from google.adk.optimization.simple_prompt_optimizer import SimplePromptOptimizer

    check(
        bool(
            getattr(
                SimplePromptOptimizer._generate_candidate_prompt,
                "_ram_usage_wrapped",
                False,
            )
        ),
        "SimplePromptOptimizer._generate_candidate_prompt is wrapped (reflect)",
    )

def check_metrics() -> None:
    """Reads the saved optimization artifacts and reports their token blocks."""
    from bank_agent.optimize import runner

    shared = runner.read_metrics()
    if shared is None:
        print("(no optimized/metrics.json yet - run an optimization first)")
    elif shared.get("tokens"):
        tokens = shared["tokens"]
        print(
            f"  latest run tokens      : {tokens.get('total', 0):,}"
            f" over {tokens.get('calls', 0)} calls"
        )
    else:
        print("  latest run tokens      : not recorded (run predates tracking)")

    archives = runner.archived_results()
    with_tokens = [item for item in archives if item.get("tokens")]
    print(
        f"  archived optimizations : {len(archives)}"
        f" ({len(with_tokens)} with token counts)"
    )
    check(
        all(
            isinstance(item["tokens"].get("total"), int)
            for item in with_tokens
        ),
        "every archived metrics.json that has 'tokens' stores an int total",
    )


def check_caption() -> None:
    from eval_pages.optimize import _tokens_caption, _tokens_details

    metrics = {
        "tokens": {
            "total": 220,
            "prompt": 180,
            "candidates": 35,
            "thoughts": 5,
            "calls": 3,
            "by_phase": {"evaluate": {"total": 155}, "reflect": {"total": 65}},
            "by_model": {"openai/gpt-6-luna": {"total": 185}},
        }
    }
    caption = _tokens_caption(metrics)
    check(
        caption == "Tokens used: **220** \u00b7 evaluate 155 \u00b7 reflect 65",
        "the caption is short: total + the two phases only",
    )
    check(
        caption is not None and "openai/gpt-6-luna" not in caption,
        "the caption no longer repeats the per-model breakdown",
    )
    details = _tokens_details(metrics)
    check(
        details is not None
        and "prompt 180" in details
        and "thoughts 5" in details
        and "openai/gpt-6-luna 185" in details,
        "the tooltip details keep prompt/output/thoughts and the per-model split",
    )
    check(
        _tokens_caption({"set_id": "x"}) is None
        and _tokens_details({"set_id": "x"}) is None,
        "metrics without a tokens block produce no caption and no details",
    )


APP = """
import sys
sys.path.insert(0, r"{root}")
import streamlit as st

from eval_pages import optimize
from bank_agent.optimize import runner

archived = runner.archived_results()
st.session_state["ram_opt_archive_dir"] = (
    archived[0]["archive_dir"] if archived else None
)
st.session_state["ram_opt_shared_run_id"] = None
optimize._comparison(False)
"""


def check_ui() -> None:
    import shutil

    from streamlit.testing.v1 import AppTest

    from bank_agent.optimize import runner

    created: str | None = None
    if not runner.archived_results():
        # A fresh project has no saved comparison yet - write one (removed again
        # below) so the comparison view has something to render.
        created = runner._archive_result(
            "check_token_usage",
            "check token usage prompt",
            {
                "set_id": "check",
                "run_id": "check_token_usage",
                "optimizer": "SimplePromptOptimizer",
                "optimizer_model": "deepseek/deepseek-chat",
                "before_val": {"average": 0.5, "passed": 1, "total": 2},
                "after_val": {"average": 0.5, "passed": 1, "total": 2},
                "tokens": {
                    "total": 220,
                    "prompt": 180,
                    "candidates": 35,
                    "thoughts": 5,
                    "calls": 3,
                    "max_prompt": 100,
                    "by_phase": {
                        "evaluate": {"total": 155},
                        "reflect": {"total": 65},
                    },
                    "by_model": {"deepseek/deepseek-chat": {"total": 220}},
                },
            },
            {"best_idx": 0},
        )
    try:
        at = AppTest.from_string(
            APP.format(root=PROJECT_ROOT), default_timeout=300
        ).run()
        if at.exception:
            for exc in at.exception:
                print("  exception:", exc.value)
            check(False, "the comparison view renders without an exception")
            return
        metrics = {item.label: item.value for item in at.metric}
        print("  metrics:", metrics)
        check(
            "tokens used" in metrics,
            "the comparison view shows a 'tokens used' metric",
        )
        check(
            metrics.get("tokens used") in {"n/a"}
            or metrics.get("tokens used", "").replace(",", "").isdigit(),
            "the 'tokens used' value is a number or n/a",
        )
    finally:
        if created:
            shutil.rmtree(created, ignore_errors=True)


def check_drain() -> None:
    """``run_sync`` drains LiteLLM's logging worker before the loop closes."""
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    from bank_agent.async_run import run_sync

    calls: list[str] = []
    original_flush = GLOBAL_LOGGING_WORKER.flush

    async def _fake_flush():
        calls.append("flush")

    async def _value():
        return 42

    async def _boom():
        raise RuntimeError("boom")

    GLOBAL_LOGGING_WORKER.flush = _fake_flush
    try:
        value = run_sync(_value())
        try:
            run_sync(_boom())
        except RuntimeError:
            raised = True
        else:
            raised = False
    finally:
        GLOBAL_LOGGING_WORKER.flush = original_flush

    check(value == 42, "run_sync returns the coroutine's result")
    check(
        calls == ["flush", "flush"],
        "run_sync drains the LiteLLM logging worker (also when the coroutine fails)",
    )
    check(raised, "run_sync re-raises the coroutine's exception")


def check_no_pending_logging_tasks() -> None:
    """Queued LiteLLM callbacks never outlive the loop ``run_sync`` created."""
    import gc
    import logging

    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    from bank_agent.async_run import run_sync

    messages: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    handler = _Capture()
    asyncio_logger = logging.getLogger("asyncio")
    asyncio_logger.addHandler(handler)

    async def _callback():
        await asyncio.sleep(0)

    async def _completion():
        GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(_callback())
        await asyncio.sleep(0)
        return "ok"

    try:
        for _ in range(3):
            run_sync(_completion())
        gc.collect()
    finally:
        asyncio_logger.removeHandler(handler)

    destroyed = [
        message for message in messages if "Task was destroyed" in message
    ]
    check(
        destroyed == [],
        "no 'Task was destroyed but it is pending!' after repeated run_sync cycles",
    )
    check(
        not GLOBAL_LOGGING_WORKER._running_tasks,
        "the LiteLLM logging worker has no task left pending",
    )


def check_leftover_logging_callbacks() -> None:
    """Callbacks left in LiteLLM's queue by a closed loop are consumed."""
    import contextvars

    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    from bank_agent.async_run import run_sync

    awaited: list[str] = []

    async def _leftover():
        awaited.append("leftover")

    class _Queue:
        """asyncio.Queue stand-in holding one never-awaited LoggingTask."""

        def __init__(self, items):
            self.items = list(items)

        def get_nowait(self):
            if not self.items:
                raise asyncio.QueueEmpty
            return self.items.pop(0)

        def task_done(self):
            pass

        async def join(self):
            return None

    worker = GLOBAL_LOGGING_WORKER
    old_queue = worker._queue
    old_loop = worker._bound_loop
    worker._queue = _Queue(
        [{"coroutine": _leftover(), "context": contextvars.copy_context()}]
    )
    worker._bound_loop = None
    try:
        async def _noop():
            return "ok"

        value = run_sync(_noop())
    finally:
        worker._queue = old_queue
        worker._bound_loop = old_loop

    check(value == "ok", "run_sync still returns its coroutine's result")
    check(
        awaited == ["leftover"],
        "run_sync awaits what a previous loop left in LiteLLM's logging queue",
    )


def check_module_reload() -> None:
    """A reloaded usage module must still drive the already-installed wrapper.

    Streamlit evicts every watched project module from ``sys.modules`` when a
    source file changes, so ``bank_agent.optimize.usage`` can exist twice. The
    wrapper installed by the first instance has to keep recording into the
    tracker of the reloaded module (shared state, not module globals).
    """
    import importlib

    from bank_agent.optimize import usage as first

    first._wrap_generate_content(_FakeModel)

    sys.modules.pop("bank_agent.optimize.usage", None)
    package = sys.modules.get("bank_agent.optimize")
    if package is not None and hasattr(package, "usage"):
        delattr(package, "usage")
    second = importlib.import_module("bank_agent.optimize.usage")
    check(second is not first, "the reloaded usage module is a new module object")

    async def _consume(model, request):
        seen = []
        async for response in model.generate_content_async(request):
            seen.append(response)
        return seen

    with second.track_usage() as tracker:
        with second.phase("reflect"):
            asyncio.run(_consume(_FakeModel(), _FakeRequest("reload/model")))

    data = tracker.as_dict()
    check(
        data["total"] == 15 and data["calls"] == 1,
        "the pre-reload wrapper records into the reloaded module's tracker",
    )
    check(
        data["by_phase"].get("reflect", {}).get("total") == 15,
        "phase attribution survives the module reload",
    )


def check_compile() -> None:
    files = (
        "bank_agent/async_run.py",
        "bank_agent/optimize/usage.py",
        "bank_agent/optimize/runner.py",
        "bank_agent/optimize/router.py",
        "bank_agent/chat_sessions.py",
        "bank_agent/online_eval.py",
        "eval_pages/optimize.py",
        "scripts/check_token_usage.py",
    )
    for relative in files:
        path = os.path.join(PROJECT_ROOT, relative)
        try:
            py_compile.compile(path, doraise=True)
        except py_compile.PyCompileError as exc:
            check(False, f"{relative} compiles ({exc})")
        else:
            check(True, f"{relative} compiles")


def main() -> int:
    check_compile()
    check_tracker()
    check_wrapper()
    check_early_closed_generator()
    check_phase_attribution()
    check_install()
    check_metrics()
    check_caption()
    check_drain()
    check_no_pending_logging_tasks()
    check_leftover_logging_callbacks()
    check_module_reload()
    check_ui()

    if FAILURES:
        print(f"\nTOKEN USAGE CHECK: FAIL ({len(FAILURES)})")
        return 1
    print("\nTOKEN USAGE CHECK: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())


