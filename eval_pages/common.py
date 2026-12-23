"""Shared helpers for the evaluation dashboard pages."""
from __future__ import annotations

import os
import sys
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bank_agent.eval_results import Case  # noqa: E402

ADK_EXE = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "adk.exe")
PYTHON_EXE = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
EVAL_SETS_DIR = os.path.join("bank_agent", "eval_sets")
EVAL_SET = os.path.join(EVAL_SETS_DIR, "credit_cards.evalset.json")


def available_eval_sets() -> list[dict[str, object]]:
    """Lists the evalsets the offline page can run (any *.json with eval_cases)."""
    import glob
    import json

    rows = []
    pattern = os.path.join(PROJECT_ROOT, EVAL_SETS_DIR, "*.json")
    for file_path in sorted(glob.glob(pattern)):
        rel = os.path.relpath(file_path, PROJECT_ROOT).replace(os.sep, "/")
        try:
            with open(file_path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            continue
        cases = data.get("eval_cases") or data.get("evalCases") or []
        if not cases:
            continue
        name = os.path.basename(file_path)
        for suffix in (".evalset.json", ".json"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        turns = sum(len(case.get("conversation") or []) for case in cases)
        rows.append(
            {"path": rel, "name": name, "cases": len(cases), "turns": turns}
        )
    return rows


SCORING_METRICS = (
    "tool_trajectory_avg_score",
    "response_match_score",
    "final_response_match_v2",
    "hallucinations_v1",
)


def status_chip(passed: bool | None) -> str:
    if passed is True:
        return "PASS"
    if passed is False:
        return "FAIL"
    return "info"


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def format_time(timestamp: float) -> str:
    if not timestamp:
        return "unknown"
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def rouge_breakdown(expected: str, actual: str) -> dict[str, Any] | None:
    """Computes a ROUGE breakdown so a low score can be explained."""
    if not expected or not actual:
        return None
    try:
        from rouge_score import rouge_scorer
    except Exception:
        return None
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    scores = scorer.score(expected, actual)
    return {
        name: {
            "precision": round(value.precision, 3),
            "recall": round(value.recall, 3),
            "fmeasure": round(value.fmeasure, 3),
        }
        for name, value in scores.items()
    }


def metrics_frame(case: Case, show_info: bool) -> pd.DataFrame:
    rows = []
    for metric in case.metrics:
        if metric.informational and not show_info:
            continue
        rows.append(
            {
                "metric": metric.name,
                "score": fmt(metric.score),
                "threshold": fmt(metric.threshold),
                "status": status_chip(metric.passed),
                "gap": fmt(metric.gap),
            }
        )
    return pd.DataFrame(rows)


def after_action(in_dialog: bool) -> None:
    """Reruns the page - or just the modal, so an open dialog stays open."""
    if in_dialog:
        try:
            st.rerun(scope="fragment")
            return
        except Exception:  # noqa: BLE001 - not inside a fragment
            pass
    st.rerun()
