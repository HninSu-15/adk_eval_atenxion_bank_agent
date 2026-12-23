"""Headless check of the Optimizer choice in the Optimize panel.

    python scripts/check_optimize_choice.py

Asserts:
  * the panel shows an "Optimizer" selectbox offering GEPA and Simple,
  * the GEPA default shows the Budget input and is labelled
    GEPARootAgentPromptOptimizer,
  * picking "Simple prompt optimizer" swaps the budget for the Simple
    iterations / batch-size inputs and labels the panel SimplePromptOptimizer,
  * switching back to GEPA brings the Budget input back - nothing raises.
"""

from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = """
import sys
sys.path.insert(0, r"{root}")
import streamlit as st

from eval_pages import optimize
from bank_agent.eval_results import list_runs
from bank_agent.optimize import router

runs = list_runs()
run = next(
    (item for item in runs if router.cached_decision(item.run_id) is not None),
    runs[0],
)
st.session_state["ram_opt_open"] = True
optimize._config_view(run, False)
"""

JOB_APP = """
import sys
sys.path.insert(0, r"{root}")
import streamlit as st

from eval_pages import optimize
from bank_agent.eval_results import list_runs
from bank_agent.optimize import router


class _FinishedJob:
    done = True
    error = None
    result = {
        "metrics": {
            "set_id": "bank_products",
            "optimizer": "SimplePromptOptimizer",
            "optimizer_model": "openai/gpt-6-luna",
            "before_val": {"average": 0.5, "passed": 1, "total": 2},
            "after_val": {"average": 0.5, "passed": 1, "total": 2},
            "tokens": {
                "total": 100,
                "prompt": 90,
                "candidates": 10,
                "thoughts": 0,
                "calls": 2,
                "by_phase": {"evaluate": {"total": 100}},
                "by_model": {"openai/gpt-6-luna": {"total": 100}},
            },
        }
    }

    def drain(self):
        return []


runs = list_runs()
run = next(
    (item for item in runs if router.cached_decision(item.run_id) is not None),
    runs[0],
)
st.session_state["ram_opt_open"] = True
if not st.session_state.get("ram_opt_job_injected"):
    # Inject the finished job once: after "New optimization" clears it, a
    # rerun must not put it back.
    st.session_state["ram_opt_job"] = _FinishedJob()
    st.session_state["ram_opt_job_injected"] = True
st.session_state.setdefault("ram_opt_logs", [])
optimize._config_view(run, False)
"""

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    print(("PASS: " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def input_labels(at) -> list[str]:
    return [str(item.label) for item in at.number_input]


def panel_text(at) -> str:
    return " ".join(str(item.value) for item in at.markdown)


def check_finished_job() -> None:
    """A finished job offers 'New optimization' and returns to the config form."""
    at = AppTest.from_string(
        JOB_APP.replace("{root}", PROJECT_ROOT), default_timeout=300
    ).run()
    if at.exception:
        for exc in at.exception:
            print("  exception:", exc.value)
        check(False, "the finished-job view renders without error")
        return
    algorithm_box = next(
        (item for item in at.selectbox if item.label == "Optimizer"), None
    )
    check(
        algorithm_box is not None and algorithm_box.disabled,
        "the configuration form is locked while the finished job is shown",
    )
    check(
        not any(item.key == "ram_opt_run" for item in at.button),
        "the finished job hides the Run optimization button",
    )
    button = next((item for item in at.button if item.key == "ram_opt_new"), None)
    check(button is not None, "a finished job offers the 'New optimization' button")
    if button is None:
        return

    at.button(key="ram_opt_new").click().run()
    if at.exception:
        for exc in at.exception:
            print("  exception:", exc.value)
        check(False, "clicking 'New optimization' renders without error")
        return
    algorithm_box = next(
        (item for item in at.selectbox if item.label == "Optimizer"), None
    )
    check(
        algorithm_box is not None and not algorithm_box.disabled,
        "clicking 'New optimization' unlocks the configuration form",
    )
    check(
        any(item.key == "ram_opt_run" for item in at.button),
        "clicking 'New optimization' shows Run optimization again",
    )
    check(
        not any(item.key == "ram_opt_new" for item in at.button),
        "the finished-job view is gone after the reset",
    )


def main() -> int:
    at = AppTest.from_string(APP.format(root=PROJECT_ROOT), default_timeout=300).run()
    if at.exception:
        for exc in at.exception:
            print("  exception:", exc.value)
        print("OPTIMIZER CHOICE CHECK: FAIL (render exception)")
        return 1

    box = next((item for item in at.selectbox if item.label == "Optimizer"), None)
    if box is None:
        print("FAIL: no 'Optimizer' selectbox in the panel")
        return 1
    options = list(box.options)
    print("  options:", options)
    check(
        any("GEPA" in option for option in options)
        and any("Simple" in option for option in options),
        "the Optimizer selectbox offers GEPA and Simple",
    )

    inputs = input_labels(at)
    print("  inputs (gepa):", inputs)
    check(
        any(label.startswith("Budget") for label in inputs),
        "GEPA (default) shows the Budget input",
    )
    check(
        "GEPARootAgentPromptOptimizer" in panel_text(at),
        "the GEPA default names GEPARootAgentPromptOptimizer",
    )

    split_box = next(
        (item for item in at.checkbox if item.key == "ram_opt_all_cases"), None
    )
    check(
        split_box is not None
        and "all cases" in str(split_box.label).lower()
        and split_box.value is False,
        "the panel offers the ADK-default 'all cases for train + validation'"
        " checkbox (off by default)",
    )

    simple_option = next(option for option in options if "Simple" in option)
    at.selectbox(key="ram_opt_algorithm").set_value(simple_option).run()
    if at.exception:
        for exc in at.exception:
            print("  exception:", exc.value)
        check(False, "switching to the Simple optimizer renders without error")
    else:
        inputs = input_labels(at)
        print("  inputs (simple):", inputs)
        check(
            any(label.startswith("Iterations") for label in inputs)
            and any(label.startswith("Batch size") for label in inputs),
            "Simple shows the Iterations and Batch size inputs",
        )
        check(
            not any(label.startswith("Budget") for label in inputs),
            "Simple hides the GEPA budget input",
        )
        check(
            "SimplePromptOptimizer" in panel_text(at),
            "the panel names SimplePromptOptimizer",
        )

    gepa_option = next(option for option in options if "GEPA" in option)
    at.selectbox(key="ram_opt_algorithm").set_value(gepa_option).run()
    if at.exception:
        for exc in at.exception:
            print("  exception:", exc.value)
        check(False, "switching back to GEPA renders without error")
    else:
        check(
            any(label.startswith("Budget") for label in input_labels(at)),
            "switching back to GEPA brings the Budget input back",
        )

    check_finished_job()

    if FAILURES:
        print(f"\nOPTIMIZER CHOICE CHECK: FAIL ({len(FAILURES)})")
        return 1
    print("\nOPTIMIZER CHOICE CHECK: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
