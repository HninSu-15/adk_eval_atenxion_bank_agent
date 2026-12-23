"""Online (live-run) evaluation page."""
from __future__ import annotations

import json
import os
import subprocess
from typing import Any

import pandas as pd
import streamlit as st

from bank_agent import online_cases
from eval_pages.common import (
    after_action,
    PROJECT_ROOT,
    PYTHON_EXE,
    fmt,
    format_time,
)


# ================================================================ online tab


def _render_result(payload: dict[str, Any]) -> None:
    """Renders one online run: per-metric summary, then per-case detail."""
    summary = payload.get("summary") or {}
    case_rows = payload.get("cases") or []

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Cases", summary.get("cases", len(case_rows)))
    col2.metric("Turns scored", summary.get("turns", 0))
    col3.metric("Criteria", len(payload.get("criteria") or []))
    col4.metric("Judge calls", payload.get("judge_calls", 0))
    st.caption(
        "run "
        + str(payload.get("run_id", ""))
        + "  \u00b7  "
        + str(payload.get("created_at", ""))
    )

    st.divider()

    for case in case_rows:
        failed = any(
            metric.get("status") in ("FAILED", "ERROR")
            for metric in case.get("metrics") or []
        )
        st.subheader(("\u274C " if failed else "\u2705 ") + str(case.get("case_id")))
        st.caption(
            f"{case.get('turns')} turns  \u00b7  session {case.get('session_id')}"
            f"  \u00b7  captured {case.get('captured_at')}"
            + (f"  \u00b7  note: {case.get('note')}" if case.get("note") else "")
        )

        metric_rows = []
        for metric in case.get("metrics") or []:
            metric_rows.append(
                {
                    "metric": metric.get("metric_name"),
                    "score": fmt(metric.get("score")),
                    "threshold": fmt(metric.get("threshold")),
                    "status": str(metric.get("status")),
                }
            )
        st.dataframe(pd.DataFrame(metric_rows), hide_index=True, width="stretch")

        for metric in case.get("metrics") or []:
            heading = (
                f"{metric.get('metric_name')}  \u00b7  score "
                f"{fmt(metric.get('score'))}  ({metric.get('status')})"
            )
            with st.expander(heading):
                if metric.get("error"):
                    st.error(metric["error"])
                turns = metric.get("turns") or []
                for turn in turns:
                    st.markdown(
                        f"**Turn {turn.get('turn')}** \u2014 score "
                        f"{fmt(turn.get('score'))} ({turn.get('status')})"
                    )
                    for rubric in turn.get("rubric_scores") or []:
                        st.markdown(
                            f"- `{rubric.get('rubric_id')}` \u2192 "
                            f"{fmt(rubric.get('score'))}: "
                            f"{rubric.get('rationale') or ''}"
                        )
                if not turns:
                    for rubric in metric.get("rubric_scores") or []:
                        st.markdown(
                            f"- `{rubric.get('rubric_id')}` \u2192 "
                            f"{fmt(rubric.get('score'))}: "
                            f"{rubric.get('rationale') or ''}"
                        )

        queries = case.get("user_queries") or []
        if queries:
            with st.expander("User turns"):
                for index, query in enumerate(queries, start=1):
                    st.markdown(f"**{index}.** {query or '(empty)'}")

        info = case.get("informational") or {}
        if info:
            st.caption(
                "informational: "
                + "  \u00b7  ".join(f"{key} {value}" for key, value in info.items())
            )
        st.divider()

def render(in_dialog: bool = False) -> None:
    """Post-run evaluation: session -> eval set -> criteria -> run -> results."""
    st.title("Post-run evaluation")
    st.caption(
        "Scores **recorded** conversations from the chat UI (`data/sessions.db`). "
        "No golden answer is needed: the rubric judges and the hallucination judge "
        "only look at what actually happened."
    )

    # --------------------------------------------------------- 1 live sessions
    with st.container(border=True):
        st.subheader("1 \u00b7 Live sessions")
        try:
            live = online_cases.live_sessions()
        except Exception as exc:  # noqa: BLE001 - surface storage problems in the UI
            live = []
            st.error("Could not read stored sessions: " + str(exc))

        if not live:
            st.info("No stored sessions yet - chat with the agent first (port 8501).")
        else:
            session_by_id = {row["id"]: row for row in live}

            def _session_label(row):
                name = (row.get("first_query") or "").strip() or row["id"]
                return (
                    name[:60]
                    + "   ("
                    + str(row.get("turns", 0))
                    + " turns \u00b7 "
                    + format_time(row["updated"])
                    + ")"
                )

            picked_session = st.selectbox(
                "Session",
                list(session_by_id),
                format_func=lambda value: _session_label(session_by_id[value]),
                key="online_session",
            )
            current = session_by_id[picked_session]
            case_name = st.text_input(
                "Eval case name",
                value=(current.get("first_query") or current["id"]),
                key="online_case_name_" + picked_session,
                help="Shown in the eval set below; the file id is derived from it.",
            )
            if st.button(
                "\u2913 Add Current Session To Eval Set",
                type="primary",
                key="online_capture",
            ):
                try:
                    path = online_cases.capture_session(
                        online_cases.DEFAULT_USER, picked_session, case_name
                    )
                    st.success("Added to the eval set: " + os.path.basename(path))
                    after_action(in_dialog)
                except Exception as exc:  # noqa: BLE001
                    st.error("Could not add the session: " + str(exc))

    # ------------------------------------------------------------ 2 eval set
    with st.container(border=True):
        st.subheader("2 \u00b7 Eval set")
        captured = online_cases.list_cases()
        picked_cases = []
        if not captured:
            st.info("The eval set is empty - add a live session above.")
        else:
            st.caption(
                str(len(captured))
                + " case(s) added from live conversations - tick the ones to score."
            )
            run_all = st.checkbox(
                "Run all (select every case)", value=False, key="online_run_all"
            )
            for index, row in enumerate(captured):
                box_col, label_col, del_col = st.columns([0.4, 6, 0.6])
                ticked = box_col.checkbox(
                    "select " + row["case_id"],
                    value=(index == 0),
                    key="pick_" + row["case_id"],
                    label_visibility="collapsed",
                )
                label_col.markdown(
                    "**"
                    + str(row.get("name") or row["case_id"])
                    + "**  \u00b7  "
                    + str(row["turns"])
                    + " turns  \u00b7  "
                    + str(row["captured_at"])
                    + "  \u00b7  `"
                    + row["case_id"]
                    + "`"
                )
                if del_col.button(
                    "\U0001F5D1", key="del_" + row["case_id"], help="Delete this case"
                ):
                    online_cases.delete_case(row["case_id"])
                    after_action(in_dialog)
                if run_all or ticked:
                    picked_cases.append(row["case_id"])

    total_turns = sum(
        row["turns"] for row in captured if row["case_id"] in picked_cases
    )

    # ----------------------------------------------------------- 3 criteria
    with st.container(border=True):
        st.subheader("3 \u00b7 Criteria")
        chosen_online: list[str] = []
        for row in online_cases.criteria_catalog():
            if row["reference_only"]:
                # Selectable for parity with manual evaluation. It needs a
                # golden answer, so it is never sent to the judge for a
                # recorded run.
                st.checkbox(
                    row["label"],
                    value=False,
                    key="on_" + row["name"],
                    help=(
                        "Needs a golden answer, so it cannot score a recorded "
                        "run. Selectable for parity with manual evaluation - "
                        "it is not sent to the judges."
                    ),
                )
                continue
            if st.checkbox(
                row["label"],
                value=True,
                key="on_" + row["name"],
                help=f"{row['name']}  \u00b7  {row['rubrics']} rubric(s)  \u00b7  "
                f"{row['samples']} sample(s)",
            ):
                chosen_online.append(row["name"])

        st.caption(
            f"{len(chosen_online)} criteria selected  \u00b7  ~"
            f"{online_cases.judge_calls(chosen_online, turns=max(1, total_turns))} "
            f"judge calls for {len(picked_cases)} case(s) / {total_turns} turn(s)"
        )
        if st.button(
            "\u25B6 Run evaluation on selected cases",
            type="primary",
            disabled=not (chosen_online and picked_cases),
            key="online_run",
        ):
            command = [PYTHON_EXE, "-m", "bank_agent.online_cli", "score"]
            for case_id in picked_cases:
                command.extend(["--case", case_id])
            command.extend(["--criteria", ",".join(chosen_online)])
            with st.spinner("Scoring the recorded runs with the judges..."):
                proc = subprocess.run(
                    command,
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=3600,
                    env={**os.environ, "PYTHONUTF8": "1"},
                )
            try:
                reply = json.loads((proc.stdout or "{}").strip().splitlines()[-1])
            except (ValueError, IndexError):
                reply = {
                    "ok": False,
                    "error": (proc.stderr or proc.stdout or "")[-2000:],
                }
            if reply.get("ok"):
                st.success(
                    "Post-run evaluation finished: " + os.path.basename(reply["path"])
                )
                after_action(in_dialog)
            else:
                st.error("Post-run evaluation failed")
                st.code(reply.get("error", ""), language="text")

    # ------------------------------------------------------------ 4 results
    with st.container(border=True):
        st.subheader("4 \u00b7 Results")
        online_runs = online_cases.list_results()
        if not online_runs:
            st.info("No post-run evaluations yet.")
        else:
            def _run_label(row):
                names = ", ".join(row.get("names") or []) or "all cases"
                return (
                    names[:48]
                    + "   ("
                    + str(row["cases"])
                    + " case(s) \u00b7 "
                    + str(row["turns"])
                    + " turns \u00b7 "
                    + str(row["created_at"])
                    + ")"
                )

            run_labels = {row["run_id"]: _run_label(row) for row in online_runs}
            picked_run = st.selectbox(
                "Online run",
                [row["run_id"] for row in online_runs],
                format_func=lambda value: run_labels[value],
                key="online_result",
            )
            picked_meta = next(
                row for row in online_runs if row["run_id"] == picked_run
            )
            st.caption("criteria: " + ", ".join(picked_meta["criteria"]))
            _render_result(online_cases.load_result(picked_run))
