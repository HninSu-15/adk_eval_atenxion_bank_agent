"""Explains *why* eval cases failed, using only what the run already stored.

The point is to stop the optimizer from being pointed at the wrong problem: a
case that failed because the agent never ran (or because the knowledge base
returned nothing) cannot be fixed by rewriting the instruction. Every cause is
reported with its evidence so a reviewer can check the claim.

Nothing here talks to a model - it reads ``eval_results.Run`` objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from bank_agent.eval_results import Case, Run, not_applicable, rubric_scores

#: Rubric ids the bank criteria config uses; keep in sync with eval_config.json.
GROUNDING_RUBRICS = frozenset({"fr_grounded_in_tool_output"})
CALCULATOR_RUBRICS = frozenset({"tu_calculator_for_numbers"})
TOOL_USE_RUBRICS = frozenset(
    {
        "tu_search_before_products",
        "tu_query_matches_question",
        "tu_no_irrelevant_tools",
        "tu_handles_failed_tool",
        "tu_tool_succeeded",
    }
)
ANSWER_RUBRICS = frozenset({"fr_answers_question", "fr_next_step"})
GROUNDING_METRIC = "hallucinations_v1"
SEMANTIC_METRIC = "final_response_match_v2"
WORDING_METRIC = "response_match_score"
TOOL_TRAJECTORY_METRIC = "tool_trajectory_avg_score"

#: Human labels for the causes, used by the UI.
CAUSE_LABELS = {
    "no_invocation": "evaluation produced no result",
    "no_tool_call": "answered without searching",
    "retrieval_empty": "search returned no result",
    "tool_sequence": "wrong/missing tool calls vs the expected trajectory",
    "grounding": "answer not grounded in the tool output",
    "tool_use": "tool-use rubric failed",
    "calculator": "FD arithmetic done without the calculator",
    "incomplete_answer": "answer missed the question / next step",
    "semantic_mismatch": "semantically off the expected answer",
    "wording_only": "only wording (ROUGE) missed",
    "unknown": "scored below threshold",
}


@dataclass
class CaseDiagnosis:
    """One failed case and the evidence for its primary cause."""

    eval_id: str
    cause: str
    detail: str
    prompt_fixable: bool
    secondary: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return CAUSE_LABELS.get(self.cause, self.cause)


@dataclass
class Verdict:
    """Aggregate diagnosis for one run."""

    cases: list[CaseDiagnosis]
    total_failed: int
    fixable: int

    @property
    def prompt_recommended(self) -> bool:
        """True when at least half of the failures are prompt-addressable."""
        if not self.total_failed:
            return False
        return self.fixable / self.total_failed >= 0.5

    @property
    def counts(self) -> dict[str, int]:
        tally: dict[str, int] = {}
        for case in self.cases:
            tally[case.cause] = tally.get(case.cause, 0) + 1
        return tally

    @property
    def summary(self) -> str:
        if not self.total_failed:
            return "No failing cases."
        parts = ", ".join(
            f"{count}x {CAUSE_LABELS.get(cause, cause)}"
            for cause, count in sorted(self.counts.items(), key=lambda kv: -kv[1])
        )
        verdict = (
            "prompt-related" if self.prompt_recommended else "not prompt-related"
        )
        return f"{self.total_failed} failure(s): {parts} - {verdict}"


def _failed_metric_names(case: Case) -> set[str]:
    return {metric.name for metric in case.metrics if metric.passed is False}


def _failed_rubric_ids(case: Case) -> set[str]:
    """Rubric ids the judge marked as failed, across the case's metrics.

    The case-level metrics only carry ADK's aggregated placeholder rationale,
    which ``rubric_scores`` drops, so the real per-rubric scores are read from
    the per-invocation metrics as well.
    """
    ids: set[str] = set()
    metrics = list(case.metrics)
    for invocation in getattr(case, "invocations", None) or []:
        metrics.extend(getattr(invocation, "metrics", None) or [])
    for metric in metrics:
        for row in rubric_scores(metric):
            if (row.get("score") or 0) < 1:
                ids.add(str(row.get("rubric_id") or ""))
    return {rubric for rubric in ids if rubric}


def diagnose_case(case: Case) -> CaseDiagnosis:
    """Classifies one failed case; the detail string is shown verbatim in the UI."""
    if not case.invocations:
        return CaseDiagnosis(
            eval_id=case.eval_id,
            cause="no_invocation",
            detail=(
                "ADK stored no invocation for this case: the agent never produced"
                " an answer (model/API error, or the retrieval tool crashed)."
            ),
            prompt_fixable=False,
        )

    tool_calls = [tool for inv in case.invocations for tool in inv.actual_tools]
    responses = [
        row.get("responses")
        for inv in case.invocations
        for row in (inv.trace or [])
        if row.get("responses")
    ]
    failed = _failed_metric_names(case)
    rubrics = _failed_rubric_ids(case)

    if not tool_calls:
        return CaseDiagnosis(
            eval_id=case.eval_id,
            cause="no_tool_call",
            detail=(
                "The agent answered without calling the bank products or FD"
                " calculator tool."
            ),
            prompt_fixable=True,
            secondary=sorted(failed),
        )

    if not responses:
        return CaseDiagnosis(
            eval_id=case.eval_id,
            cause="retrieval_empty",
            detail=(
                f"{len(tool_calls)} tool call(s) returned no result - a"
                " knowledge-base or tool problem, not an instruction problem."
            ),
            prompt_fixable=False,
            secondary=sorted(failed),
        )

    trajectory_failed = [
        metric
        for metric in case.metrics
        if metric.name == TOOL_TRAJECTORY_METRIC
        and metric.passed is False
        and not not_applicable(metric, case)
    ]
    if trajectory_failed:
        return CaseDiagnosis(
            eval_id=case.eval_id,
            cause="tool_sequence",
            detail=(
                "The search calls do not match the expected trajectory for this"
                " case (missing, extra or out of order)."
            ),
            prompt_fixable=True,
            secondary=sorted(failed - {TOOL_TRAJECTORY_METRIC}),
        )

    if rubrics & CALCULATOR_RUBRICS:
        return CaseDiagnosis(
            eval_id=case.eval_id,
            cause="calculator",
            detail=(
                "The answer did the Fixed Deposit arithmetic itself instead of"
                " using the Atenxion Bank FD Calculator."
            ),
            prompt_fixable=True,
            secondary=sorted(failed),
        )

    if GROUNDING_METRIC in failed or rubrics & GROUNDING_RUBRICS:
        return CaseDiagnosis(
            eval_id=case.eval_id,
            cause="grounding",
            detail=(
                "The judge found claims the tool output does not support."
            ),
            prompt_fixable=True,
            secondary=sorted(failed - {GROUNDING_METRIC}),
        )

    if rubrics & TOOL_USE_RUBRICS:
        return CaseDiagnosis(
            eval_id=case.eval_id,
            cause="tool_use",
            detail=(
                "A tool-use rubric failed: the agent used the wrong tool,"
                " missed the products search, or used an unnecessary tool."
            ),
            prompt_fixable=True,
            secondary=sorted(failed),
        )

    if rubrics & ANSWER_RUBRICS:
        return CaseDiagnosis(
            eval_id=case.eval_id,
            cause="incomplete_answer",
            detail=(
                "The answer did not directly address the question or offer the"
                " appropriate next step."
            ),
            prompt_fixable=True,
            secondary=sorted(failed),
        )

    if SEMANTIC_METRIC in failed:
        return CaseDiagnosis(
            eval_id=case.eval_id,
            cause="semantic_mismatch",
            detail=(
                "Grounded in the tool output, but the judge says the answer"
                " misses the expected content."
            ),
            prompt_fixable=True,
            secondary=sorted(failed - {SEMANTIC_METRIC}),
        )

    if failed == {WORDING_METRIC}:
        return CaseDiagnosis(
            eval_id=case.eval_id,
            cause="wording_only",
            detail=(
                "Only ROUGE word overlap missed: the answer may be correct in"
                " different words, so this is a weak signal."
            ),
            prompt_fixable=False,
        )

    return CaseDiagnosis(
        eval_id=case.eval_id,
        cause="unknown",
        detail="Scored below threshold: " + (", ".join(sorted(failed)) or "n/a"),
        prompt_fixable=False,
        secondary=sorted(failed),
    )


def diagnose_run(run: Run) -> Verdict:
    """Diagnoses every failed case in a stored run."""
    cases = [diagnose_case(case) for case in run.cases if not case.passed]
    fixable = sum(1 for case in cases if case.prompt_fixable)
    return Verdict(cases=cases, total_failed=len(cases), fixable=fixable)

