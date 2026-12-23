"""Parse ADK evaluation result files into a UI-friendly structure.

ADK writes one ``*.evalset_result.json`` per run under
``bank_agent/.adk/eval_history`` (override with ``ADK_EVAL_HISTORY``). Those
files are very verbose, so this module flattens them into
run -> case -> metric -> invocation objects that a dashboard or a test can use,
including the derived numbers needed to explain a failure.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HISTORY = os.path.join(PROJECT_ROOT, "bank_agent", ".adk", "eval_history")

STATUS_PASSED = 1
STATUS_FAILED = 2
STATUS_NOT_EVALUATED = 3
# ADK writes this sentence into the case-level ``details.rubric_scores`` instead of
# the judge's words; the real rationales live in the per-invocation results.
AGGREGATED_RATIONALE = "aggregated score derived from individual entries"


def history_dir() -> str:
    """Returns the directory holding the eval result files."""
    return os.getenv("ADK_EVAL_HISTORY", "").strip() or DEFAULT_HISTORY


@dataclass
class Metric:
    name: str
    score: Optional[float]
    threshold: Optional[float]
    status: int
    criterion: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)

    @property
    def passed(self) -> Optional[bool]:
        if self.status == STATUS_PASSED:
            return True
        if self.status == STATUS_FAILED:
            return False
        return None

    @property
    def informational(self) -> bool:
        return self.passed is None or self.threshold is None

    @property
    def gap(self) -> Optional[float]:
        if self.score is None or self.threshold is None:
            return None
        return round(self.score - self.threshold, 4)


@dataclass
class Invocation:
    query: str
    expected_text: str
    actual_text: str
    expected_tools: list[str]
    actual_tools: list[str]
    metrics: list[Metric]
    tokens: dict
    duration_s: Optional[float]
    trace: list[dict] = field(default_factory=list)


@dataclass
class Case:
    eval_id: str
    status: int
    metrics: list[Metric]
    invocations: list[Invocation]

    @property
    def passed(self) -> bool:
        return self.status == STATUS_PASSED


@dataclass
class Run:
    run_id: str
    eval_set_id: str
    timestamp: float
    path: str
    cases: list[Case]

    @property
    def passed(self) -> int:
        return sum(1 for case in self.cases if case.passed)

    @property
    def failed(self) -> int:
        return len(self.cases) - self.passed


def _text_of(content: Any) -> str:
    if not isinstance(content, dict):
        return ""
    chunks = [
        part.get("text") or ""
        for part in content.get("parts") or []
        if not part.get("thought")
    ]
    return "".join(chunks).strip()


def _events(invocation: dict) -> list[dict]:
    data = invocation.get("intermediate_data") or {}
    return list(data.get("invocation_events") or [])


def _tools_of(invocation: dict) -> list[str]:
    data = invocation.get("intermediate_data") or {}
    names = [call.get("name") for call in data.get("tool_uses") or [] if call.get("name")]
    if names:
        return names
    for event in _events(invocation):
        for part in (event.get("content") or {}).get("parts") or []:
            call = part.get("function_call")
            if call and call.get("name"):
                names.append(call["name"])
    return names


def _tokens_of(invocation: dict) -> dict:
    totals = {"prompt": 0, "output": 0, "total": 0}
    for event in _events(invocation):
        usage = event.get("usage_metadata") or {}
        totals["prompt"] += usage.get("prompt_token_count") or 0
        totals["output"] += usage.get("candidates_token_count") or 0
        totals["total"] += usage.get("total_token_count") or 0
    return totals


def _duration_of(invocation: dict) -> Optional[float]:
    stamps = [e.get("timestamp") for e in _events(invocation) if e.get("timestamp")]
    if len(stamps) < 2:
        return None
    return round(max(stamps) - min(stamps), 2)


def _trace_of(invocation: dict) -> list[dict]:
    rows = []
    for event in _events(invocation):
        parts = (event.get("content") or {}).get("parts") or []
        calls = [p["function_call"]["name"] for p in parts if p.get("function_call")]
        responses = [p["function_response"]["name"] for p in parts if p.get("function_response")]
        rows.append(
            {
                "agent": event.get("author", ""),
                "calls": ", ".join(calls),
                "responses": ", ".join(responses),
                "tokens": (event.get("usage_metadata") or {}).get("total_token_count"),
                "timestamp": event.get("timestamp"),
            }
        )
    return rows


def _metrics(raw_list: Any) -> list[Metric]:
    metrics = []
    for raw in raw_list or []:
        metrics.append(
            Metric(
                name=raw.get("metric_name", ""),
                score=raw.get("score"),
                threshold=raw.get("threshold"),
                status=raw.get("eval_status") or 0,
                criterion=raw.get("criterion") or {},
                details=raw.get("details") or {},
            )
        )
    return metrics


def status_text(status: int) -> str:
    """Maps an ADK eval_status integer to the label used by the dashboards."""
    if status == STATUS_PASSED:
        return "PASSED"
    if status == STATUS_FAILED:
        return "FAILED"
    return "NOT_EVALUATED"


def rubric_scores(metric: Optional["Metric"]) -> list[dict]:
    """Returns the judge verdicts stored in a metric's ``details.rubric_scores``.

    Each row is ``{"rubric_id", "score", "rationale"}``. ADK's case-level
    placeholder rationale is dropped so only real judge reasoning is shown.
    """
    if metric is None:
        return []
    rows = []
    for raw in (metric.details or {}).get("rubric_scores") or []:
        rationale = raw.get("rationale") or ""
        if AGGREGATED_RATIONALE in rationale:
            continue
        rows.append(
            {
                "rubric_id": raw.get("rubric_id") or "",
                "score": raw.get("score"),
                "rationale": rationale,
            }
        )
    return rows


def load_run(path: str) -> Run:
    """Loads one ``*.evalset_result.json`` file."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    cases = []
    for raw_case in data.get("eval_case_results") or []:
        invocations = []
        for raw_inv in raw_case.get("eval_metric_result_per_invocation") or []:
            actual = raw_inv.get("actual_invocation") or {}
            expected = raw_inv.get("expected_invocation") or {}
            invocations.append(
                Invocation(
                    query=_text_of(actual.get("user_content")),
                    expected_text=_text_of(expected.get("final_response")),
                    actual_text=_text_of(actual.get("final_response")),
                    expected_tools=_tools_of(expected),
                    actual_tools=_tools_of(actual),
                    metrics=_metrics(raw_inv.get("eval_metric_results")),
                    tokens=_tokens_of(actual),
                    duration_s=_duration_of(actual),
                    trace=_trace_of(actual),
                )
            )
        cases.append(
            Case(
                eval_id=raw_case.get("eval_id", ""),
                status=raw_case.get("final_eval_status") or 0,
                metrics=_metrics(raw_case.get("overall_eval_metric_results")),
                invocations=invocations,
            )
        )
    return Run(
        run_id=data.get("eval_set_result_id", ""),
        eval_set_id=data.get("eval_set_id", ""),
        timestamp=data.get("creation_timestamp") or 0.0,
        path=path,
        cases=cases,
    )


def list_runs(
    directory: Optional[str] = None, errors: Optional[list] = None
) -> list[Run]:
    """Loads every stored run, newest first.

    A result file that cannot be parsed is skipped so one bad file cannot hide
    the rest; pass a list as ``errors`` to collect ``(path, message)`` pairs
    instead of losing them silently.
    """
    folder = directory or history_dir()
    runs = []
    for path in glob.glob(os.path.join(folder, "*.evalset_result.json")):
        try:
            runs.append(load_run(path))
        except Exception as exc:  # noqa: BLE001 - keep the other runs visible
            if errors is not None:
                errors.append((path, str(exc)))
            continue
    runs.sort(key=lambda run: run.timestamp, reverse=True)
    return runs


def not_applicable(metric: Metric, case: Case) -> bool:
    """True when a metric cannot actually judge this case.

    ``tool_trajectory_avg_score`` compares the actual calls with the
    *expected* ones; when the eval case declares no expected calls the
    comparison is vacuously true, so the run reports 1.0 without testing
    anything. Such a verdict is shown as ``n/a`` instead of PASS.
    """
    if metric.name != "tool_trajectory_avg_score":
        return False
    return all(not invocation.expected_tools for invocation in case.invocations)


def explain(metric: Metric, invocation: Optional[Invocation] = None) -> list[str]:
    """Returns short, human readable reasons for a metric result."""
    if metric.informational:
        return []
    if metric.passed:
        return []

    notes: list[str] = []
    if metric.name == "tool_trajectory_avg_score" and invocation is not None:
        missing = [t for t in invocation.expected_tools if t not in invocation.actual_tools]
        extra = [t for t in invocation.actual_tools if t not in invocation.expected_tools]
        if missing:
            notes.append("missing tool call(s): " + ", ".join(missing))
        if extra:
            notes.append("unexpected tool call(s): " + ", ".join(extra))
        if not missing and not extra and invocation.expected_tools != invocation.actual_tools:
            match = metric.criterion.get("match_type", "EXACT")
            notes.append(f"same tools but wrong order (match type {match})")
        if not notes:
            notes.append("tool trajectory differs from the expected one")
        return notes

    if metric.name == "response_match_score":
        gap = metric.gap or 0.0
        notes.append(
            f"ROUGE score {metric.score:.3f} is {abs(gap):.3f} below the {metric.threshold:.2f} threshold"
        )
        notes.append("low word overlap - normally missing content or very different wording")
        return notes

    if metric.name == "final_response_match_v2":
        judge = (metric.criterion.get("judge_model_options") or {}).get("judge_model", "n/a")
        notes.append(f"judge {judge} rated the answer {metric.score:.2f} against a {metric.threshold:.2f} threshold")
        notes.append("compare the expected and actual answer below; ADK 2.9.2 does not store the judge rationale")
        return notes

    notes.append(f"{metric.name} scored {metric.score} below the {metric.threshold} threshold")
    return notes
