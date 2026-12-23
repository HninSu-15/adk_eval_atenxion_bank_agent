"""Eval-config + optimizer-config construction for the optimization run.

Two knobs only, on purpose:

``profile``
    ``fast``  - the two cheap, deterministic criteria (tool trajectory + ROUGE).
                Judge calls are what make an optimization expensive: the full
                config runs ~5-6 LLM judges per case, so 20 metric calls would
                turn into ~120 judge calls.
    ``full``  - exactly the criteria stored in ``eval_config.json`` (use this to
                verify a prompt that was optimized on ``fast``).

``budget``
    ``max_metric_calls`` (per-example evaluations). 20 is enough for a handful
    of cases; 50 gives GEPA room for more than one mutation.
"""

from __future__ import annotations

import json
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVAL_CONFIG_PATH = os.path.join(PROJECT_ROOT, "eval_config.json")
OPTIMIZED_DIR = os.path.join(PROJECT_ROOT, "optimized")
GEPA_RUN_DIR = os.path.join(OPTIMIZED_DIR, "gepa_runs")

#: Criteria kept by the ``fast`` profile. Everything else in eval_config.json is
#: a judge (final_response_match_v2 / hallucinations / rubric_*) or a free custom
#: metric with a 0.0 threshold, i.e. no pass/fail signal.
FAST_CRITERIA = ("tool_trajectory_avg_score", "response_match_score")

#: Optimizer models offered in the UI. ``None`` means "custom" (free text).
OPTIMIZER_MODELS = {
    "DeepSeek (auto: effort picks chat or reasoner)": None,
    "DeepSeek Chat": "deepseek/deepseek-chat",
    "DeepSeek Reasoner": "deepseek/deepseek-reasoner",
    "Gemini 2.5 Flash": "gemini-2.5-flash",
    "Gemini 2.5 Pro": "gemini-2.5-pro",
    "OpenAI GPT-6 Luna": "openai/gpt-6-luna",
    "Custom...": "",
}

REASONING_LEVELS = ("low", "medium", "high")

BUDGETS = {
    "Quick check  \u00b7  20 evaluations": 20,
    "Standard  \u00b7  50 evaluations": 50,
    "Thorough  \u00b7  100 evaluations": 100,
}

#: Optimizer choices offered in the Optimize panel. ``simple`` only applies to
#: the ``prompt`` target: ADK's ``SimplePromptOptimizer`` rewrites the root
#: instruction only (no skills), using just the current prompt + average score.
OPTIMIZER_CHOICES = {
    "GEPA root-prompt optimizer (default)": "gepa",
    "Simple prompt optimizer (cheap)": "simple",
}

#: Defaults for the ``simple`` optimizer: rewrite rounds and cases per score
#: (``SimplePromptOptimizerConfig.num_iterations`` / ``batch_size``).
SIMPLE_ITERATIONS_DEFAULT = 5
SIMPLE_BATCH_DEFAULT = 3


def resolve_model(choice: str, custom: str = "", reasoning: str = "medium") -> str:
    """Turns the UI choice into a LiteLLM model string.

    ``DeepSeek (auto)`` maps the reasoning level onto the model DeepSeek offers:
    ``medium``/``low`` use ``deepseek-chat``, ``high`` uses ``deepseek-reasoner``
    (DeepSeek has no effort parameter of its own).
    """
    value = OPTIMIZER_MODELS.get(choice, None)
    if choice == "DeepSeek (auto: effort picks chat or reasoner)":
        return (
            "deepseek/deepseek-reasoner"
            if reasoning == "high"
            else "deepseek/deepseek-chat"
        )
    if issue_is_custom(choice):
        return (custom or "").strip() or optimizer_model()
    return value or optimizer_model()


def issue_is_custom(choice: str) -> bool:
    return OPTIMIZER_MODELS.get(choice, None) == ""


def model_note(choice: str) -> str:
    """One line telling the user what a model can actually do with reasoning."""
    if choice == "DeepSeek (auto: effort picks chat or reasoner)":
        return "DeepSeek: `high` uses deepseek-reasoner, otherwise deepseek-chat."
    if choice.startswith("DeepSeek"):
        return "DeepSeek has no effort setting; pick DeepSeek Reasoner for deeper thinking."
    if choice.startswith("Gemini"):
        return "Gemini: the reasoning level maps to its thinking level."
    if choice.startswith("OpenAI"):
        return "OpenAI effort is not wired through ADK 2.9.2 - the level is ignored."
    return "Custom model: the reasoning level is ignored."


def raw_eval_config() -> dict:
    """Returns eval_config.json as a dict."""
    with open(EVAL_CONFIG_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def eval_config_payload(profile: str = "fast") -> dict:
    """Returns the eval-config payload for a profile (still a plain dict)."""
    payload = raw_eval_config()
    if profile == "full":
        return payload
    criteria = payload.get("criteria") or {}
    kept = {name: value for name, value in criteria.items() if name in FAST_CRITERIA}
    if not kept:
        kept = criteria
    return {"criteria": kept, "custom_metrics": {}}


def eval_config(profile: str = "fast"):
    """Returns the ADK ``EvalConfig`` for a profile."""
    from google.adk.evaluation.eval_config import EvalConfig

    return EvalConfig.model_validate(eval_config_payload(profile))


def optimizer_model() -> str:
    """Model used for GEPA reflection (``ADK_OPTIMIZER_MODEL``)."""
    from bank_agent.model import model_name

    return os.getenv("ADK_OPTIMIZER_MODEL", "").strip() or model_name()


def _common_optimizer_kwargs(budget: int, run_dir: str | None = None) -> dict:
    folder = run_dir or GEPA_RUN_DIR
    os.makedirs(folder, exist_ok=True)
    return {
        "optimizer_model": optimizer_model(),
        "max_metric_calls": int(budget),
        "reflection_minibatch_size": 3,
        "run_dir": folder,
    }


def _model_configuration(model_name: str, reasoning: str = "medium"):
    """Generation config for the optimizer model (shared by both optimizers).

    GPT-6 Luna only accepts its default temperature (1) and rejects an explicit
    temperature value, so only other providers get ``temperature=0.2``. Gemini
    maps ``reasoning`` onto its thinking level; other providers ignore it.
    """
    from google.genai import types

    config_kwargs: dict = {}
    if not model_name.startswith("openai/"):
        config_kwargs["temperature"] = 0.2
    if model_name.startswith("gemini"):
        levels = {
            "low": types.ThinkingLevel.LOW,
            "medium": types.ThinkingLevel.MEDIUM,
            "high": types.ThinkingLevel.HIGH,
        }
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=levels.get(reasoning, types.ThinkingLevel.MEDIUM),
            include_thoughts=True,
        )
    return types.GenerateContentConfig(**config_kwargs)


def optimizer_config(budget: int = 20, target: str = "prompt",
                     model: str | None = None, reasoning: str = "medium",
                     run_dir: str | None = None):
    """Builds the GEPA optimizer config for a routing target.

    ``target`` mirrors ``router.TARGETS``: ``prompt`` -> the root-prompt
    optimizer, ``skills`` -> the multi-component optimizer (prompt + skills).
    ``model`` overrides the optimizer model; ``reasoning`` maps to a Gemini
    thinking level (other providers have no effort parameter ADK can set).
    ``run_dir`` picks GEPA's state folder - pass a fresh one per run, because
    an existing folder makes GEPA resume the previous run (and its cached
    evaluation counts) instead of starting over.
    """
    kwargs = _common_optimizer_kwargs(budget, run_dir)
    model_name = (model or kwargs["optimizer_model"]).strip()
    kwargs["optimizer_model"] = model_name
    kwargs["model_configuration"] = _model_configuration(model_name, reasoning)

    if target == "skills":
        from google.adk.optimization.gepa_root_agent_optimizer import (
            GEPARootAgentOptimizerConfig,
        )

        return GEPARootAgentOptimizerConfig(**kwargs)

    from google.adk.optimization.gepa_root_agent_prompt_optimizer import (
        GEPARootAgentPromptOptimizerConfig,
    )

    return GEPARootAgentPromptOptimizerConfig(**kwargs)


def simple_optimizer_config(model: str | None = None,
                            reasoning: str = "medium",
                            iterations: int = SIMPLE_ITERATIONS_DEFAULT,
                            batch_size: int = SIMPLE_BATCH_DEFAULT):
    """Config for ADK's ``SimplePromptOptimizer`` (root prompt only).

    ``num_iterations`` is the number of rewrite rounds and ``batch_size`` the
    cases scored per round; there is no ``max_metric_calls`` or GEPA run_dir.
    """
    from google.adk.optimization.simple_prompt_optimizer import (
        SimplePromptOptimizerConfig,
    )

    model_name = (model or optimizer_model()).strip()
    return SimplePromptOptimizerConfig(
        optimizer_model=model_name,
        num_iterations=max(1, int(iterations)),
        batch_size=max(1, int(batch_size)),
        model_configuration=_model_configuration(model_name, reasoning),
    )


def build_optimizer(target: str, budget: int, model: str | None = None,
                    reasoning: str = "medium", run_dir: str | None = None,
                    algorithm: str = "gepa",
                    iterations: int = SIMPLE_ITERATIONS_DEFAULT,
                    batch_size: int = SIMPLE_BATCH_DEFAULT):
    """Returns ``(optimizer, config)`` for a routing target and algorithm.

    ``algorithm`` is ``gepa`` (default: the two GEPA optimizers, selected by
    ``target``) or ``simple`` (ADK's ``SimplePromptOptimizer``, root prompt
    only - ``target`` must be ``prompt``).
    """
    if target not in ("prompt", "skills"):
        raise ValueError(
            f"target '{target}' cannot be optimized by ADK's built-in"
            " optimizers (only the root prompt and skill instructions can)"
        )
    if algorithm == "simple":
        if target != "prompt":
            raise ValueError(
                "SimplePromptOptimizer only rewrites the root prompt"
                f" (target '{target}' needs the GEPA optimizer)"
            )
        from google.adk.optimization.simple_prompt_optimizer import (
            SimplePromptOptimizer,
        )

        config = simple_optimizer_config(model, reasoning, iterations, batch_size)
        return SimplePromptOptimizer(config), config
    if algorithm not in ("gepa", ""):
        raise ValueError(
            f"unknown optimizer algorithm '{algorithm}'"
            f" (expected one of: {', '.join(sorted(set(OPTIMIZER_CHOICES.values())))})"
        )
    config = optimizer_config(budget, target, model, reasoning, run_dir)
    if target == "skills":
        from google.adk.optimization.gepa_root_agent_optimizer import (
            GEPARootAgentOptimizer,
        )

        return GEPARootAgentOptimizer(config), config

    from google.adk.optimization.gepa_root_agent_prompt_optimizer import (
        GEPARootAgentPromptOptimizer,
    )

    return GEPARootAgentPromptOptimizer(config), config


def criteria_names_from_run(run) -> list[str]:
    """The criteria that were actually scored in a stored run, in order."""
    names: list[str] = []
    for case in getattr(run, "cases", []):
        for metric in case.metrics:
            if metric.name and metric.name not in names:
                names.append(metric.name)
    return names


def eval_config_from_run(run):
    """Builds the EvalConfig from the criteria this run actually used.

    This is the default for optimization: the agent is improved against exactly
    the rules it was graded on, with the same thresholds, judge models and
    rubrics from ``eval_config.json``. Raises when the run stored no scores.
    """
    from google.adk.evaluation.eval_config import EvalConfig

    names = criteria_names_from_run(run)
    if not names:
        raise ValueError(
            "this run produced no scores (no invocations were stored), so its"
            " criteria cannot be reused - re-run the evaluation first"
        )
    payload = raw_eval_config()
    criteria = payload.get("criteria") or {}
    custom = payload.get("custom_metrics") or {}
    kept = {name: criteria[name] for name in names if name in criteria}
    if not kept:
        raise ValueError(
            "none of this run's criteria (" + ", ".join(names) + ") exist in"
            " eval_config.json"
        )
    kept_custom = {name: value for name, value in custom.items() if name in kept}
    return EvalConfig.model_validate(
        {"criteria": kept, "custom_metrics": kept_custom}
    )


#: Criteria the optimizer never scores. ROUGE word overlap fails even for a
#: correct answer that is worded differently, so every candidate - seed and
#: rewrite alike - would score 0.0 and GEPA would never accept an improvement.
#: The stored run keeps its own result; only the optimizer's copy drops it.
OPTIMIZER_DROPPED_CRITERIA = ("response_match_score",)


def optimizer_eval_config(config):
    """The EvalConfig GEPA actually scores against.

    Same criteria as the stored run, minus ``OPTIMIZER_DROPPED_CRITERIA``.
    At least one criterion is always kept: a config with none cannot pass or
    fail a case, so a run graded only on ROUGE is optimized unchanged.
    """
    criteria = dict(getattr(config, "criteria", None) or {})
    kept = {
        name: value
        for name, value in criteria.items()
        if name not in OPTIMIZER_DROPPED_CRITERIA
    }
    if not kept or len(kept) == len(criteria):
        return config
    return config.model_copy(update={"criteria": kept})


def judge_metric_count(config) -> int:
    """How many criteria in a config are LLM judges (cost per case)."""
    from bank_agent.eval_criteria import judge_calls

    return judge_calls([name for name in config.criteria])


def estimate(budget: int, cases: int, judges_per_case: int = 0) -> str:
    """Short cost line for the panel."""
    total = budget * max(1, judges_per_case)
    suffix = (
        f", ~{total} judge verdicts"
        if judges_per_case
        else ", no judge calls"
    )
    return (
        f"~{budget} case evaluations over {cases} case(s){suffix}"
        f" with {optimizer_model()}"
    )
