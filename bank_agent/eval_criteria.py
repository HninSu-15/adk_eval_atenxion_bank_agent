"""Criteria catalog and per-run config filtering for offline evaluation.

``adk eval`` takes a single config file, so selecting criteria is just a matter
of writing a filtered copy of ``eval_config.json`` before the run. That is what
this module does, plus the cost estimate (judge model calls per case) needed to
warn the user in the UI.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Iterable, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_CONFIG = os.path.join(PROJECT_ROOT, "eval_config.json")
RUNS_DIR = os.path.join(PROJECT_ROOT, "data", "eval_runs")

# Number of LLM stages each judge criterion runs per sample.
JUDGE_STAGES = {
    "final_response_match_v2": 1,
    "hallucinations_v1": 2,
    "rubric_based_final_response_quality_v1": 1,
    "rubric_based_tool_use_quality_v1": 1,
    "rubric_based_multi_turn_trajectory_quality_v1": 1,
    "safety_v1": 1,
    "response_match_score": 0,
    "tool_trajectory_avg_score": 0,
}

PRESETS = {
    "Full (all criteria)": None,
    "Fast (no LLM judge)": ("tool_trajectory_avg_score", "response_match_score"),
    "Quality (judge v2 only)": (
        "tool_trajectory_avg_score",
        "response_match_score",
        "final_response_match_v2",
    ),
    "Grounding (hallucinations only)": (
        "tool_trajectory_avg_score",
        "hallucinations_v1",
    ),
}


@dataclass
class Criterion:
    name: str
    kind: str
    threshold: Optional[float]
    samples: int
    stages: int

    @property
    def judge_calls(self) -> int:
        return self.samples * self.stages

    @property
    def label(self) -> str:
        return FRIENDLY_NAMES.get(self.name, self.name)


FRIENDLY_NAMES = {
    "tool_trajectory_avg_score": "Tool usage - right tools called",
    "response_match_score": "Response similarity (ROUGE)",
    "final_response_match_v2": "Answer correctness (LLM judge)",
    "hallucinations_v1": "No hallucinations (grounded in sources)",
    "rubric_based_final_response_quality_v1": "Answer quality (rubric judge)",
    "rubric_based_tool_use_quality_v1": "Tool use quality (rubric judge)",
    "rubric_based_multi_turn_trajectory_quality_v1": (
        "Multi-turn trajectory (rubric judge)"
    ),
}

SCORING_ORDER = (
    "tool_trajectory_avg_score",
    "response_match_score",
    "final_response_match_v2",
    "hallucinations_v1",
    "rubric_based_final_response_quality_v1",
    "rubric_based_tool_use_quality_v1",
    "rubric_based_multi_turn_trajectory_quality_v1",
)


def selectable(config: Optional[dict] = None) -> list[Criterion]:
    """Returns the scoring criteria the UI lets the user pick."""
    items = {item.name: item for item in catalog(config)}
    return [items[name] for name in SCORING_ORDER if name in items]


def custom_names(config: Optional[dict] = None) -> list[str]:
    """Returns the informational custom metric names (free to run)."""
    return [item.name for item in catalog(config) if item.kind == "custom"]

def load_base_config(path: str = BASE_CONFIG) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def catalog(config: Optional[dict] = None) -> list[Criterion]:
    """Returns every criterion in the base config, with cost metadata."""
    config = config or load_base_config()
    custom = set((config.get("custom_metrics") or {}).keys())
    items: list[Criterion] = []
    for name, value in (config.get("criteria") or {}).items():
        if name in custom:
            items.append(Criterion(name, "custom", None, 0, 0))
            continue
        if isinstance(value, dict):
            options = value.get("judge_model_options") or {}
            samples = int(options.get("num_samples") or 1)
            stages = JUDGE_STAGES.get(name, 0)
            items.append(
                Criterion(
                    name,
                    "judge" if stages > 0 else "deterministic",
                    value.get("threshold"),
                    samples if stages > 0 else 0,
                    stages,
                )
            )
        else:
            items.append(Criterion(name, "deterministic", float(value), 0, 0))
    return items


def judge_calls(selected: Iterable[str], config: Optional[dict] = None) -> int:
    """Returns the number of extra LLM calls per case for the selection."""
    chosen = set(selected)
    return sum(item.judge_calls for item in catalog(config) if item.name in chosen)


def write_run_config(
    selected: Iterable[str],
    out_dir: str = RUNS_DIR,
    base_path: str = BASE_CONFIG,
) -> tuple[str, dict]:
    """Writes a filtered config containing only the selected criteria."""
    config = load_base_config(base_path)
    chosen = set(selected)
    criteria = {
        name: value
        for name, value in (config.get("criteria") or {}).items()
        if name in chosen
    }
    custom = {
        name: value
        for name, value in (config.get("custom_metrics") or {}).items()
        if name in chosen
    }
    filtered = {"criteria": criteria}
    if custom:
        filtered["custom_metrics"] = custom
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "config_" + time.strftime("%Y%m%d_%H%M%S") + ".json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(filtered, handle, indent=2)
        handle.write("\n")
    return path, filtered
