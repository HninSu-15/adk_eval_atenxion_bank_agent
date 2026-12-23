"""Token accounting for one optimization run.

ADK's optimizers report scores only: the reflection LLM's ``usage_metadata`` is
discarded by ``_gepa_utils.generate_reflection_response`` and the sampler drops
the evaluation events that carry the agent's and the judge's usage. Every one
of those calls still passes through an ADK model class, so this module wraps
``generate_content_async`` on the model classes this project uses (``LiteLlm``
for OpenAI / DeepSeek, ``Gemini`` for the Gemini optimizer models) and sums the
``usage_metadata`` of every response while a ``track_usage()`` block is active.

Reflection calls are attributed to the ``reflect`` phase by wrapping
``generate_reflection_response`` in both GEPA optimizer modules - they import
that function by name, so patching ``_gepa_utils`` alone would not be seen.

The patches are installed once per process and stay inert outside a tracked
block. The heavy imports happen inside ``track_usage()``, so importing this
module from the Streamlit page costs nothing.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib
from dataclasses import dataclass, field
from typing import Any, Iterator

#: Phase for every non-reflection call: baseline scoring, GEPA's candidate
#: evaluations (agent turns + the eval judges) and the after-validation score.
EVALUATE_PHASE = "evaluate"
#: Phase for the optimizer model's reflection calls.
REFLECT_PHASE = "reflect"

DEFAULT_PHASE = EVALUATE_PHASE

#: ADK modules whose ``generate_reflection_response`` must be wrapped: they do
#: ``from ._gepa_utils import generate_reflection_response``, so the call inside
#: their ``reflection_lm`` closure resolves against their own module globals.
_GEPA_OPTIMIZER_MODULES = (
    "google.adk.optimization.gepa_root_agent_prompt_optimizer",
    "google.adk.optimization.gepa_root_agent_optimizer",
)

_MODEL_CLASSES = (
    ("google.adk.models.lite_llm", "LiteLlm"),
    ("google.adk.models.google_llm", "Gemini"),
)

#: SimplePromptOptimizer calls the optimizer LLM directly (no
#: ``generate_reflection_response``), so its rewrite method is wrapped instead
#: to attribute those tokens to the reflect phase.
_SIMPLE_REWRITE_METHODS = (
    (
        "google.adk.optimization.simple_prompt_optimizer",
        "SimplePromptOptimizer",
        "_generate_candidate_prompt",
    ),
)

_patched = False


def _state() -> dict:
    """Process-wide holder for the active tracker and the phase ContextVar.

    Streamlit evicts every watched (project) module from ``sys.modules`` when
    a source file changes, so this module can exist twice in one process: the
    wrappers installed by the first instance would otherwise read the first
    instance's tracker while a reloaded module sets its own (nothing recorded).
    The holder therefore lives on an ADK module that is never evicted.
    """
    from google.adk.models import lite_llm

    state = getattr(lite_llm, "_ram_usage_state", None)
    if state is None:
        state = {
            "active": None,
            "phase": contextvars.ContextVar(
                "ram_optimize_phase", default=DEFAULT_PHASE
            ),
        }
        lite_llm._ram_usage_state = state
    return state


def _phase_var() -> contextvars.ContextVar:
    """The shared phase ContextVar (survives a Streamlit module reload)."""
    return _state()["phase"]


def _counter(usage: Any, name: str) -> int:
    """Reads one token counter from a usage object or plain mapping."""
    value = getattr(usage, name, None)
    if value is None and isinstance(usage, dict):
        value = usage.get(name)
    return int(value or 0)


@dataclass
class TokenUsage:
    """Token counters for one bucket: the whole run, a phase or a model."""

    prompt: int = 0
    candidates: int = 0
    thoughts: int = 0
    total: int = 0
    calls: int = 0
    max_prompt: int = 0

    def add(self, usage: Any) -> None:
        """Adds one response's ``usage_metadata`` to the counters."""
        prompt = _counter(usage, "prompt_token_count")
        candidates = _counter(usage, "candidates_token_count")
        thoughts = _counter(usage, "thoughts_token_count")
        total = _counter(usage, "total_token_count")
        self.prompt += prompt
        self.candidates += candidates
        self.thoughts += thoughts
        self.total += total or (prompt + candidates + thoughts)
        self.calls += 1
        self.max_prompt = max(self.max_prompt, prompt)

    def as_dict(self) -> dict[str, int]:
        """The counters as a JSON-friendly mapping."""
        return {
            "prompt": self.prompt,
            "candidates": self.candidates,
            "thoughts": self.thoughts,
            "total": self.total,
            "calls": self.calls,
            "max_prompt": self.max_prompt,
        }


@dataclass
class UsageTracker:
    """Token counters of one optimization run, split by phase and by model."""

    total: TokenUsage = field(default_factory=TokenUsage)
    by_phase: dict[str, TokenUsage] = field(default_factory=dict)
    by_model: dict[str, TokenUsage] = field(default_factory=dict)

    def record(self, model: str, usage: Any) -> None:
        """Records one LLM response's usage in the phase that is active now."""
        phase = _phase_var().get()
        label = (model or "").strip() or "unknown"
        self.total.add(usage)
        self.by_phase.setdefault(phase, TokenUsage()).add(usage)
        self.by_model.setdefault(label, TokenUsage()).add(usage)

    def as_dict(self) -> dict[str, Any]:
        """The whole tracker as a JSON-friendly mapping for ``metrics.json``."""
        payload: dict[str, Any] = self.total.as_dict()
        payload["by_phase"] = {
            name: bucket.as_dict() for name, bucket in self.by_phase.items()
        }
        payload["by_model"] = {
            name: bucket.as_dict() for name, bucket in self.by_model.items()
        }
        return payload


@contextlib.contextmanager
def phase(name: str) -> Iterator[None]:
    """Attributes the LLM calls made inside this block to ``name``."""
    var = _phase_var()
    token = var.set(name)
    try:
        yield
    finally:
        var.reset(token)


def _wrap_generate_content(cls: type) -> bool:
    """Wraps ``cls.generate_content_async`` to count the tokens of each call."""
    original = cls.__dict__.get("generate_content_async")
    if original is None or getattr(original, "_ram_usage_wrapped", False):
        return False

    # The shared holder (not this module) keeps the wrapper working after
    # Streamlit reloads the project modules; see _state().
    state = _state()

    async def generate_content_async(self, llm_request, stream=False):
        model = (
            getattr(llm_request, "model", None)
            or getattr(self, "model", "")
            or ""
        )
        recorded = False
        async for response in original(self, llm_request, stream):
            usage = getattr(response, "usage_metadata", None)
            if usage is not None and not recorded:
                # Record as soon as the first usage arrives, before yielding:
                # consumers such as the GEPA reflection helper and LlmAsJudge
                # take the first response and close the generator, so code
                # after the loop would never run. One call is counted once.
                recorded = True
                tracker = state.get("active")
                if tracker is not None:
                    tracker.record(str(model), usage)
            yield response

    generate_content_async._ram_usage_wrapped = True  # type: ignore[attr-defined]
    generate_content_async.__wrapped__ = original  # type: ignore[attr-defined]
    cls.generate_content_async = generate_content_async  # type: ignore[method-assign]
    return True


def _wrap_reflection(module: Any) -> bool:
    """Wraps a GEPA module's reflection call so its tokens count as reflect."""
    original = getattr(module, "generate_reflection_response", None)
    if original is None or getattr(original, "_ram_usage_wrapped", False):
        return False

    var = _phase_var()

    async def generate_reflection_response(*args, **kwargs):
        token = var.set(REFLECT_PHASE)
        try:
            return await original(*args, **kwargs)
        finally:
            var.reset(token)

    generate_reflection_response._ram_usage_wrapped = True  # type: ignore[attr-defined]
    generate_reflection_response.__wrapped__ = original  # type: ignore[attr-defined]
    module.generate_reflection_response = generate_reflection_response
    return True


def _wrap_async_method(cls: type, name: str) -> bool:
    """Wraps an async method so the LLM calls inside count as reflect."""
    original = cls.__dict__.get(name)
    if original is None or getattr(original, "_ram_usage_wrapped", False):
        return False

    var = _phase_var()

    async def wrapped(self, *args, **kwargs):
        token = var.set(REFLECT_PHASE)
        try:
            return await original(self, *args, **kwargs)
        finally:
            var.reset(token)

    wrapped._ram_usage_wrapped = True  # type: ignore[attr-defined]
    wrapped.__wrapped__ = original  # type: ignore[attr-defined]
    setattr(cls, name, wrapped)
    return True


def _install() -> None:
    """Installs the model + reflection wrappers once per process."""
    global _patched
    if _patched:
        return
    for module_name, class_name in _MODEL_CLASSES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, class_name, None)
        if isinstance(cls, type):
            _wrap_generate_content(cls)
    for module_name in _GEPA_OPTIMIZER_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        _wrap_reflection(module)
    for module_name, class_name, method_name in _SIMPLE_REWRITE_METHODS:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, class_name, None)
        if isinstance(cls, type):
            _wrap_async_method(cls, method_name)
    _patched = True


@contextlib.contextmanager
def track_usage() -> Iterator[UsageTracker]:
    """Counts every LLM token spent inside this block.

    Yields the tracker; its counters are updated live, so ``as_dict()`` can be
    read inside the block as well as after it.
    """
    tracker = UsageTracker()
    _install()
    state = _state()
    state["active"] = tracker
    try:
        yield tracker
    finally:
        state["active"] = None


__all__ = [
    "EVALUATE_PHASE",
    "REFLECT_PHASE",
    "TokenUsage",
    "UsageTracker",
    "phase",
    "track_usage",
]

