"""Decides whether an eval run should be optimized, and which optimizer to use.

Two stages, on purpose:

1. **Deterministic gate** (free, always first). Evidence that no prompt rewrite
   can fix - no invocation stored, or the search returned no passages - stops the
   flow here. This is what keeps a bad judgement call from spending budget on a
   knowledge-base or model failure.
2. **LLM router** (one cheap call). Reads the failing cases (actual vs expected,
   failed metrics, rubric rationales, tool traces) plus the agent inventory, and
   returns a strict JSON decision: does it need optimization, which component,
   why, with evidence.

The router only *recommends*: the UI still requires a click, and its answer is
checked against the agent's capabilities before anything runs.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field

from bank_agent.async_run import run_sync
from bank_agent.eval_results import rubric_scores

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
ROUTING_FILE = os.path.join(PROJECT_ROOT, "optimized", "routing.json")

#: Causes that no instruction change can fix.
BLOCKING_CAUSES = frozenset({"no_invocation", "retrieval_empty"})

TARGETS = ("prompt", "skills", "sub_agent", "none")

#: Targets ADK's built-in optimizers can actually write. This deployment has
#: no skills, and the built-in optimizers rewrite only the root (router)
#: prompt - a sub-agent prompt cannot be rewritten by them.
SUPPORTED_TARGETS = ("prompt",)

TARGET_LABELS = {
    "prompt": "Root (router) agent prompt",
    "skills": "Skill instructions",
    "sub_agent": "Sub-agent prompts",
    "none": "None",
}

#: Plain-English explanation per rule cause (shown to non-technical readers).
CAUSE_STORY = {
    "no_invocation": (
        "the evaluation never got an answer back (model/API error or the"
        " tool failed), so there was nothing to grade"
    ),
    "no_tool_call": "the agent answered without using the bank products tool first",
    "retrieval_empty": (
        "the tool ran but came back empty, so the agent had nothing to base an"
        " answer on"
    ),
    "tool_sequence": (
        "the agent used tools differently from what the case expects (missing,"
        " extra or out-of-order calls)"
    ),
    "grounding": "the answer stated product details the tool output does not support",
    "tool_use": "the agent used the wrong tool, skipped a needed one or used an extra one",
    "calculator": (
        "the answer did the Fixed Deposit arithmetic itself instead of using"
        " the Atenxion Bank FD Calculator"
    ),
    "incomplete_answer": "the answer did not directly address the question or next step",
    "semantic_mismatch": (
        "the answer was grounded in the tool output, but it misses what the"
        " case expects"
    ),
    "wording_only": (
        "the answer looks substantively right but is worded differently from the"
        " reference - a wording score, not a correctness verdict"
    ),
    "unknown": "the answer scored below the configured threshold",
}

#: Short, human phrasing for the rule causes used in the verdict sentence.
CAUSE_SHORT = {
    "no_invocation": "the evaluation got no answer back",
    "retrieval_empty": "the tool calls returned no result",
    "no_tool_call": "the agent did not use the products tool",
    "tool_sequence": "the tool calls did not match what the case expects",
    "grounding": "the answers were not grounded in the tool output",
    "tool_use": "the tool use did not follow the instructions",
    "calculator": "the answers did the FD arithmetic without the calculator",
    "incomplete_answer": "the answers missed the question or next step",
    "semantic_mismatch": "the answers missed the expected content",
    "wording_only": "only the wording differed from the reference",
    "unknown": "the answers scored below the threshold",
}

PROMPT = """You are explaining an agent evaluation to a business user.

You get one JSON object with:
  - "inventory": the agent's capabilities (tools, the skill toolset with each
    skill's name and description, sub-agents)
  - "cases": one entry per eval case, with outcome ("pass"/"fail"), the
    rule-based cause, failed metrics, expected and actual answers, failed
    rubrics.

For EVERY case write one short sentence in plain English saying why it passed
or failed. No metric names, no jargon, no ids. Then decide:
  1. Can rewriting an instruction plausibly fix the failures?
  2. Which component: "prompt" (root instruction), "skills" (SkillToolset
     instructions), "sub_agent" (a sub-agent instruction), "none" (not an
     instruction problem: data, retrieval, model or scope).
  3. One verdict sentence telling the user what to do next.

Rules:
  - Grounded and merely worded differently is NOT an instruction problem.
  - "skills" only when inventory.has_skills is true; "sub_agent" only when
    inventory.has_sub_agents is true.
  - This deployment's built-in optimizer can rewrite ONLY the root
    (intent_router_agent) instruction: choose "prompt" only when editing that
    root instruction could plausibly fix the failures (routing, hand-off or
    refusal rules). If the fix needs the products_info_agent's own
    instruction, answer "sub_agent" - the UI will report that it cannot be
    rewritten.
  - Prefer "none" over guessing.
Reply with JSON only, no prose, no code fences:
{"case_notes": [{"case": "<id>", "outcome": "pass"|"fail", "why": "<sentence>"}],
 "needed": true|false, "target": "prompt"|"skills"|"sub_agent"|"none",
 "reason": "<verdict sentence>", "evidence": ["<case id>", "<metric>"],
 "confidence": 0.0-1.0}"""


@dataclass
class RoutingDecision:
    """The recommendation shown in the UI (and stored for audit)."""

    needed: bool
    target: str
    reason: str
    evidence: list[str] = field(default_factory=list)
    confidence: float = 0.0
    source: str = "rules"          # rules | llm | fallback
    model: str = ""
    run_id: str = ""
    error: str = ""
    supported: bool = True
    case_notes: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def label(self) -> str:
        if not self.needed:
            return "No optimization"
        name = TARGET_LABELS.get(self.target, self.target)
        return name + ("" if self.supported else " (unsupported)")

    @property
    def optimizer_label(self) -> str:
        """Which ADK optimizer would run for this target."""
        return {
            "prompt": "GEPARootAgentPromptOptimizer",
            "skills": "GEPARootAgentOptimizer",
        }.get(self.target, "none")


def inventory() -> dict:
    """What the agent can actually be optimized for (lazy import: heavy)."""
    try:
        from google.adk.tools.skill_toolset import SkillToolset

        from bank_agent.agent import root_agent

        tools = [type(tool).__name__ for tool in (root_agent.tools or [])]
        skills = [
            {"name": skill.name, "description": skill.description}
            for tool in (root_agent.tools or [])
            if isinstance(tool, SkillToolset)
            for skill in tool.skills
        ]
        sub_agents = len(root_agent.sub_agents or [])
        return {
            "agent": getattr(root_agent, "name", ""),
            "tools": tools,
            "skills": skills,
            "has_skills": bool(skills) or any("SkillToolset" in name for name in tools),
            "has_sub_agents": sub_agents > 0,
            "sub_agents": sub_agents,
        }
    except Exception as exc:  # noqa: BLE001 - the router must still answer
        return {"error": f"{type(exc).__name__}: {exc}", "has_skills": False,
                "has_sub_agents": False, "sub_agents": 0, "tools": [], "skills": []}


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip().replace("\r", " ")
    return text[:limit] + ("..." if len(text) > limit else "")


def _cases_payload(run, verdict) -> list[dict]:
    """Compact, evidence-only view of every case (pass and fail)."""
    diagnoses = {case.eval_id: case for case in verdict.cases}
    payload: list[dict] = []
    for case in run.cases:
        diagnosis = diagnoses.get(case.eval_id)
        invocation = case.invocations[0] if case.invocations else None
        failed_metrics = [
            {
                "name": metric.name,
                "score": metric.score,
                "threshold": metric.threshold,
            }
            for metric in case.metrics
            if metric.passed is False
        ]
        rubrics = [
            {"id": row.get("rubric_id"), "rationale": _clip(row.get("rationale"), 200)}
            for metric in case.metrics
            for row in rubric_scores(metric)
            if (row.get("score") or 0) < 1
        ]
        payload.append(
            {
                "case": case.eval_id,
                "outcome": "fail" if diagnosis else "pass",
                "rule_cause": diagnosis.cause if diagnosis else "",
                "rule_detail": diagnosis.detail if diagnosis else "",
                "failed_metrics": failed_metrics[:6],
                "expected": _clip(invocation.expected_text, 700) if invocation else "",
                "actual": _clip(invocation.actual_text, 700) if invocation else "",
                "tools_called": invocation.actual_tools if invocation else [],
                "tool_responses": (
                    sum(1 for row in (invocation.trace or []) if row.get("responses"))
                    if invocation
                    else 0
                ),
                "failed_rubrics": rubrics[:6],
            }
        )
    return payload


def _extract_json(text: str) -> dict:
    """Pulls the first JSON object out of a model reply."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object in the router reply")
    return json.loads(text[start : end + 1])


async def _ask(prompt: str, model: str) -> str:
    """One non-thinking call to the configured model."""
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types

    from bank_agent.model import get_router_model

    request = LlmRequest(
        model=model,
        config=types.GenerateContentConfig(temperature=0.0),
        contents=[
            types.Content(role="user", parts=[types.Part(text=prompt)])
        ],
    )
    text = ""
    async for response in get_router_model().generate_content_async(request):
        content = response.content
        if not content or not content.parts:
            continue
        for part in content.parts:
            if part.text and not getattr(part, "thought", False):
                text += part.text
    return text


def rule_case_notes(run, verdict) -> list[dict]:
    """One plain-English line per case, built without any model call."""
    by_id = {case.eval_id: case for case in run.cases}
    diagnoses = {case.eval_id: case for case in verdict.cases}
    notes: list[dict] = []
    for eval_case in run.cases:
        diagnosis = diagnoses.get(eval_case.eval_id)
        invocation = eval_case.invocations[0] if eval_case.invocations else None
        if diagnosis is not None:
            notes.append(
                {
                    "case": eval_case.eval_id,
                    "outcome": "fail",
                    "why": CAUSE_STORY.get(diagnosis.cause, diagnosis.detail),
                }
            )
            continue
        responses = (
            sum(1 for row in (invocation.trace or []) if row.get("responses"))
            if invocation
            else 0
        )
        searched = bool(invocation.actual_tools) if invocation else False
        detail = "met every scored criterion"
        if searched and responses:
            detail += f", grounded in {responses} tool response(s)"
        elif searched:
            detail += ", and it called the bank products tool"
        notes.append({"case": eval_case.eval_id, "outcome": "pass", "why": detail})
    return notes


def _rules_only(run, verdict) -> RoutingDecision | None:
    """Blocking / empty verdicts that need no model call."""
    if not verdict.total_failed:
        return RoutingDecision(
            needed=False,
            target="none",
            reason="Every case passed, so there is nothing to optimize.",
            confidence=1.0,
            source="rules",
            case_notes=rule_case_notes(run, verdict),
        )
    blocking = [case for case in verdict.cases if case.cause in BLOCKING_CAUSES]
    if blocking:
        phrases = sorted({CAUSE_SHORT.get(case.cause, case.cause) for case in blocking})
        return RoutingDecision(
            needed=False,
            target="none",
            reason=(
                f"{len(blocking)} of {verdict.total_failed} failures are not an"
                f" instruction problem \u2014 {', '.join(phrases)}. Fix that and"
                " re-run the evaluation."
            ),
            evidence=sorted({case.eval_id for case in blocking})[:5],
            confidence=0.95,
            source="rules",
            case_notes=rule_case_notes(run, verdict),
        )
    return None


def _fallback(run, verdict, inv: dict, model: str, exc: Exception) -> RoutingDecision:
    """Router unavailable: keep the deterministic verdict, flag low confidence."""
    fixable = verdict.fixable
    return RoutingDecision(
        needed=fixable > 0,
        target="prompt" if fixable > 0 else "none",
        reason=(
            f"Router unavailable ({type(exc).__name__}); using the rule-based"
            f" verdict: {verdict.fixable}/{verdict.total_failed} failure(s) are"
            " prompt-addressable."
        ),
        evidence=sorted(
            case.eval_id for case in verdict.cases if case.prompt_fixable
        )[:5],
        confidence=0.3,
        source="fallback",
        model=model,
        run_id=run.run_id,
        error=f"{type(exc).__name__}: {exc}",
        case_notes=rule_case_notes(run, verdict),
    )


def route(run, verdict=None, model: str | None = None) -> RoutingDecision:
    """Deterministic gate, then one LLM call, then the capability check."""
    from bank_agent.failure_reasons import diagnose_run
    from bank_agent.model import model_name

    verdict = verdict or diagnose_run(run)
    decision = _rules_only(run, verdict)
    if decision is not None:
        decision.run_id = run.run_id
        return decision

    inv = inventory()
    model = model or os.getenv("ADK_ROUTER_MODEL", "").strip() or model_name()
    payload = {
        "inventory": inv,
        "eval_set": run.eval_set_id,
        "cases": _cases_payload(run, verdict),
    }
    prompt = PROMPT + "\n\nINPUT:\n" + json.dumps(payload, ensure_ascii=False, indent=1)

    try:
        reply = run_sync(_ask(prompt, model))
        data = _extract_json(reply)
        target = str(data.get("target") or "none").strip().lower()
        if target not in TARGETS:
            target = "none"
        confidence = float(data.get("confidence") or 0.0)
        notes = [
            {
                "case": str(note.get("case") or ""),
                "outcome": str(note.get("outcome") or "fail").lower(),
                "why": str(note.get("why") or "").strip()[:300],
            }
            for note in (data.get("case_notes") or [])
            if isinstance(note, dict) and note.get("case")
        ]
        decision = RoutingDecision(
            needed=bool(data.get("needed"))
            and target in ("prompt", "skills", "sub_agent"),
            target=target,
            reason=str(data.get("reason") or "").strip()[:400],
            evidence=[str(item)[:80] for item in (data.get("evidence") or [])][:8],
            confidence=max(0.0, min(1.0, confidence)),
            source="llm",
            model=model,
            run_id=run.run_id,
            case_notes=notes or rule_case_notes(run, verdict),
        )
    except Exception as exc:  # noqa: BLE001 - never break the panel
        return _fallback(run, verdict, inv, model, exc)

    # Capability check: report unsupported targets instead of silently rewriting
    # them, so the UI can show the router's real recommendation.
    if decision.target == "skills" and not inv.get("has_skills"):
        decision.supported = False
        decision.reason += " (no SkillToolset on this agent)"
    elif decision.target == "sub_agent" and not inv.get("has_sub_agents"):
        decision.supported = False
        decision.reason += " (this agent has no sub-agents)"
    elif decision.target == "sub_agent":
        decision.supported = False
        decision.reason += (
            " (ADK's built-in optimizers cannot rewrite sub-agent prompts;"
            " a custom optimizer is required)"
        )
    elif decision.target in ("prompt", "skills"):
        decision.supported = True
    else:
        decision.supported = True

    if not decision.reason:
        decision.reason = "The router returned no reason."
    return decision


def _load_cache() -> dict:
    if not os.path.exists(ROUTING_FILE):
        return {}
    try:
        with open(ROUTING_FILE, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def save_decision(decision: RoutingDecision) -> None:
    """Stores the decision (audit trail, one entry per run id)."""
    cache = _load_cache()
    cache[decision.run_id or f"run-{int(time.time())}"] = decision.as_dict()
    os.makedirs(os.path.dirname(ROUTING_FILE), exist_ok=True)
    with open(ROUTING_FILE, "w", encoding="utf-8") as handle:
        json.dump(cache, handle, indent=2, ensure_ascii=False)


def cached_decision(run_id: str) -> RoutingDecision | None:
    """Returns a stored decision for this run, if any."""
    raw = _load_cache().get(run_id)
    if not raw:
        return None
    known = {field.name for field in RoutingDecision.__dataclass_fields__.values()}
    return RoutingDecision(**{key: value for key, value in raw.items() if key in known})


def route_cached(run, force: bool = False) -> RoutingDecision:
    """Returns the cached decision, or computes (and stores) a new one."""
    if not force:
        stored = cached_decision(run.run_id)
        if stored is not None:
            return stored
    decision = route(run)
    save_decision(decision)
    return decision


