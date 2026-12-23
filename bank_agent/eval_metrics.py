"""Informational (custom) efficiency metrics for the Atenxion Bank agents.

ADK has no built-in efficiency metrics; these are registered through
``EvalConfig.custom_metrics``. ADK clears the threshold before calling them, so
they are reported informationally - they do not gate pass/fail.

Stored invocations carry structure (tool calls, event authors, final text) but
no latency or token usage, so the metrics measure *behavioural* efficiency:

* ``tool_call_count``      - total tool calls per case
* ``retrieval_call_count`` - how many times the knowledge base was searched
* ``agent_hop_count``      - how many distinct agents produced events
* ``response_length_chars``- size of the final answer (verbosity proxy)

Each function matches the signature ADK expects:
    fn(eval_metric, actual_invocations, expected_invocations, scenario)
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from google.adk.evaluation.eval_metrics import EvalStatus
from google.adk.evaluation.evaluator import EvaluationResult
from google.adk.evaluation.evaluator import PerInvocationResult

RETRIEVAL_TOOL = "search_bank_knowledge"


def _events(invocation: Any) -> list[Any]:
    """Returns the recorded events of an invocation, if any."""
    data = getattr(invocation, "intermediate_data", None)
    return list(getattr(data, "invocation_events", None) or [])


def _tool_calls(invocation: Any) -> list[Any]:
    """Returns the tool calls of an invocation in chronological order."""
    data = getattr(invocation, "intermediate_data", None)
    calls = list(getattr(data, "tool_uses", None) or [])
    if calls:
        return calls
    for event in _events(invocation):
        content = getattr(event, "content", None)
        for part in getattr(content, "parts", None) or []:
            call = getattr(part, "function_call", None)
            if call is not None:
                calls.append(call)
    return calls


def _final_text(invocation: Any) -> str:
    """Returns the final answer text of an invocation."""
    response = getattr(invocation, "final_response", None)
    parts = getattr(response, "parts", None) or []
    return "".join(
        part.text
        for part in parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    )


def _build(actual_invocations: list[Any], score_for: Callable[[Any], float]) -> EvaluationResult:
    """Builds an informational EvaluationResult from a per-invocation scorer."""
    per_invocation = []
    total = 0.0
    for invocation in actual_invocations:
        score = float(score_for(invocation))
        total += score
        per_invocation.append(
            PerInvocationResult(
                actual_invocation=invocation,
                score=score,
                eval_status=EvalStatus.NOT_EVALUATED,
            )
        )
    return EvaluationResult(
        overall_score=total,
        overall_eval_status=EvalStatus.NOT_EVALUATED,
        per_invocation_results=per_invocation,
    )


def tool_call_count(
    eval_metric: Any,
    actual_invocations: list[Any],
    expected_invocations: Optional[list[Any]] = None,
    conversation_scenario: Any = None,
) -> EvaluationResult:
    """Counts every tool call made while answering."""
    return _build(actual_invocations, lambda inv: len(_tool_calls(inv)))


def retrieval_call_count(
    eval_metric: Any,
    actual_invocations: list[Any],
    expected_invocations: Optional[list[Any]] = None,
    conversation_scenario: Any = None,
) -> EvaluationResult:
    """Counts knowledge-base searches (repeated searches cost latency)."""
    return _build(
        actual_invocations,
        lambda inv: len(
            [call for call in _tool_calls(inv) if getattr(call, "name", "") == RETRIEVAL_TOOL]
        ),
    )


def agent_hop_count(
    eval_metric: Any,
    actual_invocations: list[Any],
    expected_invocations: Optional[list[Any]] = None,
    conversation_scenario: Any = None,
) -> EvaluationResult:
    """Counts distinct agents that produced events (routing depth)."""

    def scorer(invocation: Any) -> float:
        agents = {
            getattr(event, "author", "") for event in _events(invocation)
        } - {""}
        return float(len(agents))

    return _build(actual_invocations, scorer)


def response_length_chars(
    eval_metric: Any,
    actual_invocations: list[Any],
    expected_invocations: Optional[list[Any]] = None,
    conversation_scenario: Any = None,
) -> EvaluationResult:
    """Measures final answer length in characters (verbosity proxy)."""
    return _build(actual_invocations, lambda inv: len(_final_text(inv)))
