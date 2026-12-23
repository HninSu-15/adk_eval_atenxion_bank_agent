"""Online (live-run) scoring: recorded sessions -> ADK metric evaluators.

Unlike the offline suite (``adk eval`` re-runs the agent and compares it with a
golden answer), this module scores **recorded** conversations: the events the
chat UI already stores in ``data/sessions.db``. Only reference-free metrics are
used - the three rubric judges and ``hallucinations_v1`` - because the offline
criteria that need a golden answer raise without an expected invocation.

This module imports ``google.adk.evaluation`` (which pulls
``google-cloud-aiplatform``, about 1 GB), so the dashboard never imports it: it
shells out to ``python -m bank_agent.online_cli score ...`` instead.
"""

from __future__ import annotations

import inspect
import json
import os
from datetime import datetime
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from google.adk.evaluation.app_details import AgentDetails  # noqa: E402
from google.adk.evaluation.app_details import AppDetails  # noqa: E402
from google.adk.evaluation.eval_case import Invocation  # noqa: E402
from google.adk.evaluation.eval_case import InvocationEvent  # noqa: E402
from google.adk.evaluation.eval_case import InvocationEvents  # noqa: E402
from google.adk.evaluation.eval_metrics import EvalMetric  # noqa: E402
from google.adk.evaluation.eval_metrics import HallucinationsCriterion  # noqa: E402
from google.adk.evaluation.eval_metrics import LlmAsAJudgeCriterion  # noqa: E402
from google.adk.evaluation.eval_metrics import RubricsBasedCriterion  # noqa: E402
from google.adk.evaluation.metric_evaluator_registry import (  # noqa: E402
    DEFAULT_METRIC_EVALUATOR_REGISTRY,
)
from google.genai import types as genai_types  # noqa: E402

from bank_agent import online_cases as cases  # noqa: E402
from bank_agent.async_run import run_sync  # noqa: E402

RUBRIC_METRICS = (
    "rubric_based_final_response_quality_v1",
    "rubric_based_tool_use_quality_v1",
    "rubric_based_multi_turn_trajectory_quality_v1",
)


# ------------------------------------------------------- agent -> AppDetails


def _agent_tools(agent: Any) -> list[Any]:
    """Returns the genai tool declarations of one agent."""
    declarations = []
    for tool in getattr(agent, "tools", None) or []:
        getter = getattr(tool, "_get_declaration", None)
        if getter is None:
            continue
        try:
            declaration = getter()
        except Exception:  # noqa: BLE001 - a broken tool must not break scoring
            continue
        if declaration is not None:
            declarations.append(declaration)
    return (
        [genai_types.Tool(function_declarations=declarations)] if declarations else []
    )


def _walk_agents(agent: Any, seen: set[str] | None = None) -> list[Any]:
    """Walks the agent tree (sub_agents / transfer targets)."""
    seen = seen if seen is not None else set()
    name = getattr(agent, "name", "") or ""
    if not name or name in seen:
        return []
    seen.add(name)
    found = [agent]
    for child in getattr(agent, "sub_agents", None) or []:
        found.extend(_walk_agents(child, seen))
    return found


def app_details() -> AppDetails:
    """Builds the AppDetails the rubric judges read (instructions + tools)."""
    from bank_agent.agent import root_agent

    details: dict[str, AgentDetails] = {}
    for agent in _walk_agents(root_agent):
        instruction = getattr(agent, "instruction", "")
        details[agent.name] = AgentDetails(
            name=agent.name,
            instructions=instruction if isinstance(instruction, str) else "",
            tool_declarations=_agent_tools(agent),
        )
    return AppDetails(agent_details=details)



# ------------------------------------------------- events -> Invocation list


def _visible_text(event: Any) -> str:
    """Returns the user-visible text of an event (thoughts excluded)."""
    parts = getattr(getattr(event, "content", None), "parts", None) or []
    return "".join(
        part.text
        for part in parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    ).strip()


def _has_tool_activity(event: Any) -> bool:
    parts = getattr(getattr(event, "content", None), "parts", None) or []
    return any(
        getattr(part, "function_call", None) is not None
        or getattr(part, "function_response", None) is not None
        for part in parts
    )


def _as_events(raw: list[Any]) -> list[Any]:
    """Accepts stored event dicts or ADK events, returning ADK events."""
    from google.adk.events import Event

    events = []
    for item in raw:
        events.append(
            item if not isinstance(item, dict) else Event.model_validate(item)
        )
    return events


def _final_content(event: Any) -> Any:
    """Returns the answer parts of an event, dropping the model's reasoning."""
    content = getattr(event, "content", None)
    if content is None:
        return None
    parts = [
        part
        for part in (content.parts or [])
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    ]
    if not parts:
        return None
    return genai_types.Content(
        role=getattr(content, "role", "model") or "model", parts=parts
    )

def to_invocations(raw_events: list[Any]) -> list[Invocation]:
    """Groups stored session events into one ``Invocation`` per user turn."""
    events = _as_events(raw_events)
    details = app_details()

    turns: list[list[Any]] = []
    for event in events:
        if (getattr(event, "author", "") or "") == "user":
            turns.append([event])
        elif turns:
            turns[-1].append(event)

    invocations: list[Invocation] = []
    for index, turn in enumerate(turns):
        user_event, agent_events = turn[0], turn[1:]
        text_events = [event for event in agent_events if _visible_text(event)]
        final_event = text_events[-1] if text_events else None

        invocation_events = []
        for event in agent_events:
            content = getattr(event, "content", None)
            if event is final_event and not _has_tool_activity(event):
                # The final text travels in `final_response`; keep the event for
                # its author/grounding metadata but drop the duplicated content.
                content = None
            invocation_events.append(
                InvocationEvent(
                    author=getattr(event, "author", "") or "agent",
                    content=content,
                    grounding_metadata=getattr(event, "grounding_metadata", None),
                )
            )

        invocations.append(
            Invocation(
                invocation_id=(
                    getattr(user_event, "invocation_id", "") or f"inv-{index + 1}"
                ),
                user_content=user_event.content,
                final_response=_final_content(final_event),
                intermediate_data=InvocationEvents(invocation_events=invocation_events),
                creation_timestamp=float(getattr(user_event, "timestamp", 0) or 0),
                app_details=details,
            )
        )
    return invocations


# ------------------------------------------------------------------- scoring


def _criterion_for(name: str, block: dict[str, Any]) -> Any:
    """Builds the criterion object the metric's evaluator expects."""
    if name in RUBRIC_METRICS:
        return RubricsBasedCriterion.model_validate(block)
    if name == "hallucinations_v1":
        return HallucinationsCriterion.model_validate(block)
    return LlmAsAJudgeCriterion.model_validate(block)


def build_metrics(names: list[str]) -> list[EvalMetric]:
    """Turns the selected criterion names into evaluator-ready metrics."""
    criteria = cases.load_config().get("criteria") or {}
    metrics = []
    for name in names:
        block = criteria.get(name)
        if not block:
            continue
        metrics.append(
            EvalMetric(metric_name=name, criterion=_criterion_for(name, block))
        )
    return metrics


def _rubric_rows(scores: Any) -> list[dict[str, Any]]:
    rows = []
    for score in scores or []:
        rows.append(
            {
                "rubric_id": score.rubric_id,
                "score": score.score,
                "rationale": (score.rationale or "")[:1200],
            }
        )
    return rows


def _metric_row(metric: EvalMetric, result: Any) -> dict[str, Any]:
    """Converts one EvaluationResult into a JSON/dashboard friendly row."""
    threshold = (
        metric.criterion.threshold if metric.criterion is not None else metric.threshold
    )
    turns = []
    for index, per_turn in enumerate(result.per_invocation_results or []):
        turns.append(
            {
                "turn": index + 1,
                "score": per_turn.score,
                "status": per_turn.eval_status.name,
                "rubric_scores": _rubric_rows(per_turn.rubric_scores),
            }
        )
    return {
        "metric_name": metric.metric_name,
        "threshold": threshold,
        "score": result.overall_score,
        "status": result.overall_eval_status.name,
        "rubric_scores": _rubric_rows(result.overall_rubric_scores),
        "turns": turns,
    }


def _text_of(content: Any) -> str:
    parts = getattr(content, "parts", None) or []
    return "".join(part.text for part in parts if getattr(part, "text", None)).strip()


def _informational(invocations: list[Invocation]) -> dict[str, Any]:
    """Free local metrics: tool calls, retrieval calls, hops, answer length."""
    tool_calls = 0
    retrieval_calls = 0
    authors: set[str] = set()
    chars = 0
    for invocation in invocations:
        data = invocation.intermediate_data
        events = data.invocation_events if isinstance(data, InvocationEvents) else []
        for event in events:
            authors.add(event.author)
            for part in (event.content.parts if event.content else []) or []:
                call = getattr(part, "function_call", None)
                if call is not None:
                    tool_calls += 1
                    if "search" in (call.name or "").lower():
                        retrieval_calls += 1
        chars += len(_text_of(invocation.final_response))
    return {
        "tool_call_count": tool_calls,
        "retrieval_call_count": retrieval_calls,
        "agent_hop_count": len(authors),
        "response_length_chars": chars,
    }


async def _score_case(case: dict[str, Any], metrics: list[EvalMetric]) -> dict[str, Any]:
    """Scores one captured case with every selected metric."""
    invocations = to_invocations(case.get("events") or [])
    rows = []
    for metric in metrics:
        try:
            evaluator = DEFAULT_METRIC_EVALUATOR_REGISTRY.get_evaluator(metric)
            outcome = evaluator.evaluate_invocations(invocations, None, None)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            rows.append(_metric_row(metric, outcome))
        except Exception as exc:  # noqa: BLE001 - one metric must not kill the run
            rows.append(
                {
                    "metric_name": metric.metric_name,
                    "threshold": None,
                    "score": None,
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                    "rubric_scores": [],
                    "turns": [],
                }
            )
    return {
        "case_id": case.get("case_id", ""),
        "name": case.get("name") or case.get("case_id", ""),
        "session_id": case.get("session_id", ""),
        "note": case.get("note", ""),
        "captured_at": case.get("captured_at", ""),
        "turns": len(invocations),
        "user_queries": [
            _text_of(invocation.user_content) for invocation in invocations
        ],
        "metrics": rows,
        "informational": _informational(invocations),
    }


async def _score_cases(
    selected: list[dict[str, Any]], metrics: list[EvalMetric]
) -> list[dict[str, Any]]:
    results = []
    for case in selected:
        results.append(await _score_case(case, metrics))
    return results


# ------------------------------------------------------------ run + results


def summarize(case_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates pass/fail counts and mean scores per metric."""
    per_metric: dict[str, dict[str, Any]] = {}
    for case in case_rows:
        for metric in case.get("metrics") or []:
            name = metric.get("metric_name", "")
            bucket = per_metric.setdefault(
                name, {"scores": [], "passed": 0, "failed": 0, "not_evaluated": 0}
            )
            score = metric.get("score")
            if isinstance(score, (int, float)):
                bucket["scores"].append(float(score))
            status = metric.get("status")
            if status == "PASSED":
                bucket["passed"] += 1
            elif status == "FAILED":
                bucket["failed"] += 1
            else:
                bucket["not_evaluated"] += 1

    rows: dict[str, dict[str, Any]] = {}
    for name, bucket in per_metric.items():
        scores = bucket.pop("scores")
        rows[name] = {
            "mean_score": (sum(scores) / len(scores)) if scores else None,
            **bucket,
        }
    return {
        "cases": len(case_rows),
        "turns": sum(case.get("turns", 0) or 0 for case in case_rows),
        "per_metric": rows,
    }


def run_online_eval(
    case_ids: list[str], criteria: list[str], note: str = ""
) -> str:
    """Scores the selected cases with the selected criteria; returns the file."""
    if not case_ids:
        raise ValueError("select at least one captured case")
    metrics = build_metrics(criteria)
    if not metrics:
        raise ValueError("select at least one criterion")

    selected = [cases.load_case(case_id) for case_id in case_ids]
    results = run_sync(_score_cases(selected, metrics))
    estimated = sum(
        cases.judge_calls(criteria, turns=max(1, case.get("turns", 1) or 1))
        for case in selected
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {
        "source": "online",
        "run_id": f"online_{stamp}",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "criteria": list(criteria),
        "judge_calls": estimated,
        "cases": results,
        "summary": summarize(results),
    }
    cases._ensure_dir(cases.RESULTS_DIR)
    path = os.path.join(cases.RESULTS_DIR, payload["run_id"] + ".json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path
