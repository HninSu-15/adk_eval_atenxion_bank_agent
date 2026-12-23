"""Manual evaluation page: results of ``adk eval`` runs."""
from __future__ import annotations

import json
import os
import subprocess

import pandas as pd
import streamlit as st

from bank_agent.eval_criteria import (
    custom_names,
    judge_calls,
    selectable,
    write_run_config,
)
from bank_agent.eval_results import (
    Case,
    Run,
    explain,
    history_dir,
    list_runs,
    rubric_scores,
    status_text,
)
from eval_pages.common import (
    after_action,
    available_eval_sets,
    ADK_EXE,
    EVAL_SET,
    EVAL_SETS_DIR,
    PROJECT_ROOT,
    SCORING_METRICS,
    fmt,
    format_time,
    metrics_frame,
    rouge_breakdown,
)


# =============================================================== offline tab


def _render_case(case: Case, show_info: bool) -> None:
    """Renders one offline case: metrics, why it failed, expected vs actual."""
    st.subheader(("\u2705 " if case.passed else "\u274C ") + case.eval_id)
    st.dataframe(metrics_frame(case, show_info), hide_index=True, width="stretch")

    for metric in case.metrics:
        if not metric.name.startswith("rubric_based"):
            continue
        heading = (
            f"{metric.name}  \u00b7  score {fmt(metric.score)}"
            f"  ({status_text(metric.status)})"
        )
        with st.expander(heading):
            printed = False
            for index, item in enumerate(case.invocations, start=1):
                turn_metric = next(
                    (turn for turn in item.metrics if turn.name == metric.name), None
                )
                rows = rubric_scores(turn_metric)
                if not rows:
                    continue
                st.markdown(
                    f"**Turn {index}** \u2014 score {fmt(turn_metric.score)}"
                    f" ({status_text(turn_metric.status)})"
                )
                for rubric in rows:
                    st.markdown(
                        f"- `{rubric['rubric_id']}` \u2192 {fmt(rubric['score'])}: "
                        f"{rubric['rationale']}"
                    )
                printed = True
            if not printed:
                for rubric in rubric_scores(metric):
                    st.markdown(
                        f"- `{rubric['rubric_id']}` \u2192 {fmt(rubric['score'])}: "
                        f"{rubric['rationale']}"
                    )

    invocation = case.invocations[0] if case.invocations else None
    failures = [metric for metric in case.metrics if metric.passed is False]

    if failures:
        st.markdown("**Why it failed**")
        for metric in failures:
            st.markdown(
                f"- **{metric.name}** scored {fmt(metric.score)} against "
                f"{fmt(metric.threshold)}"
            )
            for note in explain(metric, invocation):
                st.markdown(f"    - {note}")
            if metric.name == "response_match_score" and invocation is not None:
                breakdown = rouge_breakdown(
                    invocation.expected_text, invocation.actual_text
                )
                if breakdown:
                    summary = " \u00b7 ".join(
                        f"{name} precision {value['precision']} / recall "
                        f"{value['recall']} / f1 {value['fmeasure']}"
                        for name, value in breakdown.items()
                    )
                    st.markdown("    - ROUGE breakdown: " + summary)

    with st.expander("Expected vs actual", expanded=not case.passed):
        for index, item in enumerate(case.invocations, start=1):
            if len(case.invocations) > 1:
                st.markdown(f"**Turn {index}**")
            st.markdown("*query:* " + (item.query or "-"))
            left, right = st.columns(2)
            with left:
                st.markdown("**Expected**")
                st.markdown(item.expected_text or "_(none)_")
            with right:
                st.markdown("**Actual**")
                st.markdown(item.actual_text or "_(none)_")
            st.markdown(
                "**Tools** \u2014 expected: "
                + (", ".join(item.expected_tools) or "none")
                + "  \u00b7  actual: "
                + (", ".join(item.actual_tools) or "none")
            )
            if item.tokens.get("total"):
                st.caption(
                    f"tokens: prompt {item.tokens['prompt']} \u00b7 output "
                    f"{item.tokens['output']} \u00b7 total {item.tokens['total']}"
                )
            else:
                st.caption(
                    "tokens/duration: not stored per invocation in ADK 2.9.2 "
                    "(native efficiency criteria arrive with ADK 2.13)"
                )
            if item.trace:
                with st.expander("Event trace"):
                    st.dataframe(
                        pd.DataFrame(item.trace), hide_index=True, width="stretch"
                    )


def _render_run(run: Run, only_failed: bool, show_info: bool,
                in_dialog: bool = False) -> None:
    """Header, KPIs, the Optimize entry point and per-case blocks for one run."""
    st.title(run.eval_set_id.replace("_", " ").title() + " \u2014 evaluation")
    st.caption("run " + run.run_id + "  \u00b7  " + format_time(run.timestamp))

    scoring = [
        metric
        for case in run.cases
        for metric in case.metrics
        if metric.name in SCORING_METRICS and not metric.informational
    ]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Cases", len(run.cases))
    col2.metric("Passed", run.passed)
    col3.metric("Failed", run.failed)
    average = (
        sum(metric.score or 0.0 for metric in scoring) / len(scoring) if scoring else 0.0
    )
    col4.metric("Avg scoring metric", f"{average:.3f}")

    # The Optimize entry point lives where the threshold line used to be:
    # one button, one place, always visible (disabled when nothing failed).
    from eval_pages.optimize import render_block

    render_block(run, in_dialog)

    st.divider()

    visible = [case for case in run.cases if case.passed or not only_failed]
    if not visible:
        st.success("No failing cases in this run.")
    for case in visible:
        _render_case(case, show_info)
        st.divider()



def render(in_dialog: bool = False) -> None:
    """Manual evaluation: test set -> criteria -> run -> results (with history)."""
    st.subheader("Manual evaluation")
    st.caption(
        "Runs `adk eval` against a curated evalset and scores every case against"
        " its golden answer."
    )

    # ---------------------------------------------------------------- test set
    with st.container(border=True):
        st.markdown("**1 \u00b7 Test set**")
        uploaded = st.file_uploader(
            "Upload an evalset (.json)", type=["json"], key="offline_upload"
        )
        if uploaded is not None:
            try:
                payload = json.loads(uploaded.getvalue().decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                st.error("Could not read that file: " + str(exc))
            else:
                cases = payload.get("eval_cases") or payload.get("evalCases") or []
                if not cases:
                    st.error("That file has no eval_cases - not an evalset.")
                else:
                    stem = os.path.basename(uploaded.name).replace(".evalset.json", ".json")
                    stem = os.path.splitext(stem)[0]
                    target = os.path.join(PROJECT_ROOT, EVAL_SETS_DIR, stem + ".evalset.json")
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with open(target, "w", encoding="utf-8") as handle:
                        json.dump(payload, handle, indent=2, ensure_ascii=False)
                    st.success(
                        "Saved " + str(len(cases)) + " case(s) to bank_agent/eval_sets/"
                        + os.path.basename(target) + " - it is listed below."
                    )

        eval_sets = available_eval_sets()
        set_paths = [row["path"] for row in eval_sets] or [EVAL_SET]
        set_details = {row["path"]: row for row in eval_sets}
        chosen_set = st.selectbox(
            "Test set",
            set_paths,
            index=set_paths.index(EVAL_SET) if EVAL_SET in set_paths else 0,
            format_func=lambda value: (
                value
                + "  \u00b7  "
                + str(set_details.get(value, {}).get("cases", 0))
                + " case(s) \u00b7 "
                + str(set_details.get(value, {}).get("turns", 0))
                + " turn(s)"
            ),
            key="offline_eval_set",
            help="Every *.json in bank_agent/eval_sets that contains eval_cases",
        )

    with st.container(border=True):
        # ---------------------------------------------------------------- criteria
        st.markdown("**2 \u00b7 Criteria**")
        items = selectable()
        chosen_offline: list[str] = []
        for item in items:
            cost = (
                f"{item.judge_calls} judge call(s) per case"
                if item.judge_calls
                else "no extra LLM calls"
            )
            if st.checkbox(
                item.label,
                value=True,
                key="crit_" + item.name,
                help=f"{item.name} - {cost}",
            ):
                chosen_offline.append(item.name)
        st.caption(
            f"{len(chosen_offline)} of {len(items)} criteria selected  \u00b7  "
            f"extra judge calls per case: {judge_calls(chosen_offline)}"
            "  \u00b7  informational metrics are always included (free)"
        )
        if st.button(
            "\u25B6 Run evaluation",
            type="primary",
            disabled=not chosen_offline,
            key="run_offline",
        ):
            config_path, _unused = write_run_config(
                list(chosen_offline) + custom_names()
            )
            st.caption("config: " + os.path.basename(config_path))
            with st.spinner("Running adk eval, this can take a minute..."):
                proc = subprocess.run(
                    [
                        ADK_EXE,
                        "eval",
                        "bank_agent",
                        chosen_set,
                        "--config_file_path",
                        config_path,
                    ],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=1800,
                    env={**os.environ, "PYTHONUTF8": "1"},
                )
            if proc.returncode == 0:
                st.success("Evaluation finished - see the result below")
            else:
                st.error("Evaluation failed (exit " + str(proc.returncode) + ")")
                with st.expander("adk eval output"):
                    st.code((proc.stderr or proc.stdout or "")[-3000:], language="text")
            if in_dialog:
                st.caption("Press any control to refresh, or reopen Evaluate.")
            else:
                st.rerun()
    with st.container(border=True):
        # ----------------------------------------------------------------- results
        st.markdown("**3 \u00b7 Results**")
        history_path = history_dir()
        try:
            shown_history = os.path.relpath(history_path, PROJECT_ROOT)
        except ValueError:
            shown_history = history_path
        if os.getenv("ADK_EVAL_HISTORY", "").strip():
            st.warning(
                "ADK_EVAL_HISTORY is set - results are read from " + history_path
            )
        run_errors: list = []
        runs_available = list_runs(errors=run_errors)
        if not runs_available:
            st.info(
                "No manual runs yet - pick a test set and press Run evaluation above."
            )
            return

        labels = {
            run.run_id: f"{run.eval_set_id} \u00b7 {format_time(run.timestamp)} \u00b7 "
            f"{run.passed}\u2713/{run.failed}\u2717"
            for run in runs_available
        }
        pick_col, failed_col, info_col = st.columns(
            [3, 1.2, 1.5], vertical_alignment="bottom"
        )
        selected_id = pick_col.selectbox(
            "Result",
            [run.run_id for run in runs_available],
            format_func=lambda value: labels[value],
            key="offline_result_run",
            help="Newest run first - pick any older run to inspect it",
        )
        only_failed = failed_col.checkbox("Only failed cases", value=False)
        show_info = info_col.checkbox("Informational metrics", value=True)
        st.caption(
            "History: "
            + shown_history
            + "  \u00b7  runs: "
            + str(len(runs_available))
            + "  \u00b7  newest is shown first"
        )
        if run_errors:
            with st.expander(
                str(len(run_errors)) + " result file(s) could not be read"
            ):
                for bad_path, message in run_errors:
                    st.markdown(
                        "- `" + os.path.basename(bad_path) + "` \u2014 " + message
                    )

        selected_run: Run = next(
            item for item in runs_available if item.run_id == selected_id
        )
        _render_run(selected_run, only_failed, show_info, in_dialog)
