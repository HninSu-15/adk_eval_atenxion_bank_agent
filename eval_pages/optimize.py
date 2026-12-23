"""Optimize panel + prompt comparison for a finished manual-evaluation run.

Rendered from ``eval_pages.offline._render_run``: the block replaces the old
"Thresholds: ..." caption, and the panel is a floating overlay (the same pattern
as ``_render_create_panel``) because nested ``st.dialog`` calls are illegal
inside the Evaluate modal.

Heavy imports (ADK optimization, GEPA) happen only when the user presses Run,
so opening the Evaluate modal stays as fast as before.
"""

from __future__ import annotations

import difflib
import os
import time

import streamlit as st

from eval_pages.common import SCORING_METRICS, after_action, fmt, format_time
from bank_agent.eval_results import Run
from bank_agent.failure_reasons import diagnose_run
from bank_agent.optimize.router import TARGET_LABELS

PANEL_KEY = "offline_optimize_panel"
COMPARE_KEY = "offline_optimize_compare"

#: Layout for the Optimize panel (floating overlay over the Evaluate dialog,
#: where a nested st.dialog is illegal) and the Review card.
_OPTIMIZE_CSS = """
<style>
div.ram-modal-backdrop {
  position: fixed; inset: 0; background: rgba(15, 23, 42, .45);
  z-index: 999998;
}
div.st-key-offline_optimize_panel,
div.st-key-offline_optimize_compare {
  position: fixed !important;
  top: 5vh; left: 50%; transform: translateX(-50%);
  width: min(1150px, 94vw); max-height: 88vh; overflow-y: auto;
  background: #ffffff; border: 1px solid #E3C6C9; border-radius: 14px;
  padding: 1rem 1.2rem 1.2rem; box-shadow: 0 24px 60px rgba(15, 23, 42, .35);
  z-index: 999999;
}
div.st-key-offline_optimize_card,
div.st-key-offline_optimize_card > div[data-testid="stVerticalBlockBorderWrapper"] {
  background: #ffffff !important;
  border: 1px solid #CFD3D8 !important;
  border-radius: 14px !important;
  box-shadow: 0 6px 18px rgba(15, 23, 42, .12),
              0 1px 3px rgba(15, 23, 42, .08) !important;
}
div.st-key-offline_optimize_card {
  padding: 0.9rem 1rem 0.7rem !important;
}
</style>
"""


def _inject_css() -> None:
    """Adds the panel/card CSS once per browser session."""
    if st.session_state.get("ram_opt_css"):
        return
    st.markdown(_OPTIMIZE_CSS, unsafe_allow_html=True)
    st.session_state["ram_opt_css"] = True


def _thresholds(run: Run) -> dict[str, float]:
    """The thresholds that gated this run, in scoring order."""
    found: dict[str, float] = {}
    for case in run.cases:
        for metric in case.metrics:
            if metric.name in SCORING_METRICS and metric.threshold is not None:
                found.setdefault(metric.name, metric.threshold)
    return found


def _rerun(in_dialog: bool) -> None:
    """Reruns the page, or just the modal fragment when inside the dialog."""
    if in_dialog:
        try:
            st.rerun(scope="fragment")
            return
        except Exception:  # noqa: BLE001 - not inside a fragment
            pass
    st.rerun()


def _open(readonly: bool) -> None:
    st.session_state["ram_opt_open"] = True
    st.session_state["ram_opt_readonly"] = readonly
    st.session_state["ram_opt_view"] = "config"


def _close(in_dialog: bool) -> None:
    job = st.session_state.get("ram_opt_job")
    if job is not None and getattr(job, "done", False):
        # A finished job only keeps the panel on its result view; drop it so
        # the next Optimize click opens a fresh configuration form.
        st.session_state.pop("ram_opt_job", None)
        st.session_state.pop("ram_opt_logs", None)
    st.session_state.pop("ram_opt_open", None)
    st.session_state.pop("ram_opt_readonly", None)
    st.session_state.pop("ram_opt_view", None)
    after_action(in_dialog)


def _short_id(eval_id: str, limit: int = 48) -> str:
    text = (eval_id or "").replace("_", " ").strip()
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def _tokens_caption(metrics: dict) -> str | None:
    """One short caption line with the tokens an optimization run spent.

    ``metrics["tokens"]`` is written by ``optimize.runner.run_optimize``;
    older archives predate the counter and simply show "n/a" in the metric.
    Only the total and the two phases are shown - the full breakdown lives in
    ``_tokens_details`` (the caption's tooltip).
    """
    tokens = metrics.get("tokens") or {}
    total = tokens.get("total") or 0
    if not total:
        return None
    separator = " \u00b7 "
    line = f"Tokens used: **{total:,}**"
    phases = tokens.get("by_phase") or {}
    if phases:
        line += separator + separator.join(
            f"{name} {bucket.get('total', 0):,}"
            for name, bucket in phases.items()
        )
    return line


def _tokens_details(metrics: dict) -> str | None:
    """The long token breakdown (prompt/output/thoughts, phase, model)."""
    tokens = metrics.get("tokens") or {}
    total = tokens.get("total") or 0
    if not total:
        return None
    separator = " \u00b7 "
    parts = [
        f"prompt {tokens.get('prompt', 0):,}",
        f"output {tokens.get('candidates', 0):,}",
    ]
    if tokens.get("thoughts"):
        parts.append(f"thoughts {tokens['thoughts']:,}")
    if tokens.get("calls"):
        parts.append(f"{tokens['calls']:,} LLM calls")
    if tokens.get("max_prompt"):
        parts.append(f"largest call prompt {tokens['max_prompt']:,}")
    line = separator.join(parts)
    phases = tokens.get("by_phase") or {}
    if phases:
        line += separator + separator.join(
            f"{name} {bucket.get('total', 0):,}"
            for name, bucket in phases.items()
        )
    models = tokens.get("by_model") or {}
    if models:
        line += separator + separator.join(
            f"{name} {bucket.get('total', 0):,}"
            for name, bucket in models.items()
        )
    return line


def _render_notes(notes: list[dict]) -> None:
    """One plain-English line per case: why it passed, why it failed."""
    if not notes:
        st.caption("No case notes yet.")
        return
    for note in notes:
        icon = "\u2705" if note.get("outcome") == "pass" else "\u274c"
        st.markdown(
            f"{icon} **{_short_id(note.get('case', ''))}** \u2014 {note.get('why', '')}"
        )


def render_block(run: Run, in_dialog: bool = False) -> None:
    """One card: per-case reasoning, a recommendation, and the Optimize action.

    The review runs on its own: the first time a run is shown it gets one LLM
    call (``router.route_cached``) and the decision is cached, so every later
    render is free. The model only explains the results and names a target;
    an optimization starts only when the user clicks Optimize and then Run
    optimization in the panel.
    """
    from bank_agent.optimize import router

    _inject_css()
    verdict = diagnose_run(run)
    decision = router.cached_decision(run.run_id)
    if decision is None:
        with st.spinner("Reviewing the evaluation results..."):
            decision = router.route_cached(run)
    notes = (
        decision.case_notes
        if decision is not None and decision.case_notes
        else router.rule_case_notes(run, verdict)
    )

    with st.container(border=True, key="offline_optimize_card"):
        head, meta_col, thr_col = st.columns([3.2, 1.0, 1.0],
                                             vertical_alignment="center")
        head.markdown("**Review**")
        if decision is not None:
            meta_col.caption(f"confidence {decision.confidence:.2f}")
        with thr_col.popover("\u24d8 thresholds", help="Criteria that gated this run"):
            _render_thresholds(run)

        _render_notes(notes)
        st.divider()

        if decision is None:
            # route_cached falls back to the rule verdict instead of raising,
            # so this only happens if the router module itself is unavailable.
            st.caption("The results could not be reviewed right now.")
        elif decision.needed and decision.supported:
            st.markdown(
                f"**Recommendation:** the **{TARGET_LABELS[decision.target]}**"
                f" can be improved \u2014 {decision.reason}"
            )
            st.caption(
                "Routes to `" + decision.optimizer_label + "` (GEPA). "
                "Click Optimize to review the configuration first."
            )
        elif decision.needed and not decision.supported:
            st.markdown(
                f"**Recommendation:** the **{TARGET_LABELS[decision.target]}**"
                f" needs work \u2014 {decision.reason}"
            )
            st.warning("ADK's built-in optimizers cannot rewrite that.")
        else:
            st.markdown(f"**No optimization needed** \u2014 {decision.reason}")

        if decision is not None:
            if decision.source == "fallback" and decision.error:
                st.warning(
                    "The review model could not be reached, so this is the"
                    " rule-based verdict: " + decision.error
                )
                if st.button(
                    "Retry analysis (1 LLM call)",
                    key="offline_optimize_analyse",
                ):
                    with st.spinner("Reviewing the evaluation results..."):
                        router.route_cached(run, force=True)
                    st.rerun()
            elif decision.source == "llm":
                st.caption(
                    f"auto-reviewed by `{decision.model}` \u00b7 cached for"
                    " this run \u00b7 nothing runs until you press Run optimization"
                )
            else:
                st.caption(
                    "reviewed by the rule engine (no model call needed) \u00b7"
                    " cached for this run"
                )

        can_run = bool(
            decision is not None and decision.needed and decision.supported
        )
        cols = st.columns([1.0, 3.0], vertical_alignment="center")
        cols[0].button(
            "\u26a1 Optimize",
            type="primary",
            key="offline_optimize_btn",
            disabled=not can_run,
            on_click=_open,
            args=(False,),
            help=(
                "Review the optimizer configuration, then run it"
                if can_run
                else "Not recommended for this run"
            ),
        )
        from bank_agent.optimize import runner as optimize_runner

        saved_results = optimize_runner.archived_results(run.run_id)
        shared_metrics = optimize_runner.read_metrics()
        shared_matches_run = bool(
            shared_metrics
            and shared_metrics.get("run_id") == run.run_id
            and optimize_runner.read_instruction()
        )
        legacy_shared_matches_set = bool(
            shared_metrics
            and not shared_metrics.get("run_id")
            and shared_metrics.get("set_id") == run.eval_set_id
            and optimize_runner.read_instruction()
        )
        # Older artifacts may have been written to the shared files and have
        # no run id; include one as a fallback only when no run-specific result
        # exists for this set.
        if not saved_results and not shared_matches_run and not legacy_shared_matches_set:
            legacy_shared_matches_set = bool(
                shared_metrics
                and shared_metrics.get("set_id") == run.eval_set_id
                and optimize_runner.read_instruction()
            )
        has_saved_result = bool(
            saved_results or shared_matches_run or legacy_shared_matches_set
        )
        if saved_results:
            # One direct button per Review card: use the newest archive for this
            # exact evaluation run. Older archives remain available on disk but
            # are not ambiguous in the Review card.
            selected_saved = saved_results[0]
            if cols[1].button(
                "View saved comparison",
                key=f"offline_optimize_saved_compare_{run.run_id}",
                help="Open the newest optimization saved for this evaluation run",
            ):
                st.session_state["ram_opt_open"] = True
                st.session_state["ram_opt_readonly"] = False
                st.session_state["ram_opt_view"] = "compare"
                st.session_state["ram_opt_archive_dir"] = selected_saved.get("archive_dir")
                st.session_state["ram_opt_shared_run_id"] = None
                _rerun(in_dialog)
        elif has_saved_result and cols[1].button(
            "View saved comparison",
            key=f"offline_optimize_saved_compare_{run.run_id}",
            help="Reopen the saved optimization result for this evaluation run",
        ):
            st.session_state["ram_opt_open"] = True
            st.session_state["ram_opt_readonly"] = False
            st.session_state["ram_opt_view"] = "compare"
            st.session_state["ram_opt_shared_run_id"] = (
                run.run_id if shared_matches_run else None
            )
            st.session_state["ram_opt_archive_dir"] = None
            _rerun(in_dialog)
        if not can_run:
            if not has_saved_result:
                cols[1].caption("Nothing to configure for this run.")

    if st.session_state.get("ram_opt_open"):
        render_panel(run, in_dialog)


def _render_thresholds(run: Run) -> None:
    thresholds = _thresholds(run)
    if not thresholds:
        st.caption("No thresholds were recorded for this run.")
        return
    for name, value in thresholds.items():
        st.markdown(f"- `{name}` \u2265 {fmt(value)}")


def render_panel(run: Run, in_dialog: bool = False) -> None:
    """Floating overlay: config -> live log -> result (same pattern as Create)."""
    _inject_css()
    st.markdown('<div class="ram-modal-backdrop"></div>', unsafe_allow_html=True)
    with st.container(key=PANEL_KEY):
        if st.session_state.get("ram_opt_view") == "compare":
            _comparison(in_dialog)
        else:
            _config_view(run, in_dialog)


def _config_view(run: Run, in_dialog: bool) -> None:
    head, close_col = st.columns([6, 1], vertical_alignment="center")
    head.markdown("**\u26a1 Optimize agent**")
    if close_col.button("\u2715", key="ram_opt_close", help="Close"):
        _close(in_dialog)

    readonly = bool(st.session_state.get("ram_opt_readonly"))
    st.caption(
        f"run {run.eval_set_id}  \u00b7  {format_time(run.timestamp)}  \u00b7  "
        f"{run.passed}/{len(run.cases)} passed"
    )

    from bank_agent.optimize import router
    from bank_agent.optimize.configs import (
        OPTIMIZER_CHOICES,
        OPTIMIZER_MODELS,
        REASONING_LEVELS,
        SIMPLE_BATCH_DEFAULT,
        SIMPLE_ITERATIONS_DEFAULT,
        criteria_names_from_run,
        estimate,
        eval_config_from_run,
        issue_is_custom,
        judge_metric_count,
        model_note,
        resolve_model,
    )

    decision = router.cached_decision(run.run_id)
    target = decision.target if decision is not None and decision.needed else "prompt"
    busy = bool(st.session_state.get("ram_opt_job"))

    algorithm_choice = st.selectbox(
        "Optimizer",
        list(OPTIMIZER_CHOICES),
        key="ram_opt_algorithm",
        disabled=busy or target != "prompt",
        help=(
            "GEPA: reflects on the failing cases with the eval feedback."
            " Simple: cheap rewrite loop that only sees the current prompt"
            " and its average score (root prompt only)."
        ),
    )
    algorithm = OPTIMIZER_CHOICES.get(algorithm_choice, "gepa")
    simple = algorithm == "simple"

    if simple:
        optimizer_name = "SimplePromptOptimizer"
    elif decision is not None and decision.needed:
        optimizer_name = decision.optimizer_label
    else:
        optimizer_name = "GEPARootAgentPromptOptimizer"
    st.markdown(f"**{optimizer_name}**")

    names = criteria_names_from_run(run)
    st.markdown("**Criteria (reused from this run)**")
    st.caption(", ".join(names) if names else "none recorded for this run")

    all_cases = st.checkbox(
        "Use all cases for train + validation (ADK default, no held-out split)",
        value=False,
        key="ram_opt_all_cases",
        disabled=busy,
        help=(
            "ADK's default when only a train set is given: the same cases"
            " train the optimizer and validate candidates (optimistic score,"
            " GEPA warns about the overlap). Off = every third case is held"
            " out for validation."
        ),
    )
    split = not all_cases

    config = None
    config_error = None
    try:
        config = eval_config_from_run(run)
    except ValueError as exc:
        config_error = str(exc)
        st.error(config_error)

    model_choice = st.selectbox(
        "Optimizer model",
        list(OPTIMIZER_MODELS),
        key="ram_opt_model",
        disabled=busy,
        help="The model that reads the failures and rewrites the instruction",
    )
    custom_model = ""
    if issue_is_custom(model_choice):
        custom_model = st.text_input(
            "Custom model (LiteLLM name)",
            key="ram_opt_model_custom",
            disabled=busy,
            placeholder="e.g. deepseek/deepseek-chat",
        )
    reasoning = st.selectbox(
        "Reasoning level",
        list(REASONING_LEVELS),
        index=1,
        key="ram_opt_reasoning",
        disabled=busy,
        help="How much thinking the optimizer model may spend per rewrite",
    )
    st.caption(model_note(model_choice))
    model_name = resolve_model(model_choice, custom_model, reasoning)

    if simple:
        iterations = st.number_input(
            "Iterations (rewrite rounds)",
            min_value=1,
            max_value=50,
            value=SIMPLE_ITERATIONS_DEFAULT,
            step=1,
            key="ram_opt_iterations",
            disabled=busy,
            help="How many rewrite -> score rounds the simple optimizer runs",
        )
        batch_size = st.number_input(
            "Batch size (cases per score)",
            min_value=1,
            max_value=20,
            value=SIMPLE_BATCH_DEFAULT,
            step=1,
            key="ram_opt_batch",
            disabled=busy,
            help="Training cases scored for each candidate prompt",
        )
        budget = 0
        st.caption(
            f"Estimated cost: ~{(int(iterations) + 1) * int(batch_size)} case"
            f" scores over {int(iterations)} rewrite round(s) + final validation"
            f" \u00b7 no GEPA reflection \u00b7 model `{model_name}`"
        )
    else:
        iterations = SIMPLE_ITERATIONS_DEFAULT
        batch_size = SIMPLE_BATCH_DEFAULT
        budget = st.number_input(
            "Budget (max case evaluations)",
            min_value=1,
            value=20,
            step=1,
            key="ram_opt_budget_calls",
            disabled=busy,
            help=(
                "Maximum GEPA metric calls - one call evaluates one case. Any"
                " number works; below about twice the number of cases GEPA stops"
                " before it proposes a rewritten prompt."
            ),
        )
        judges = judge_metric_count(config) if config is not None else 0
        st.caption(
            "Estimated cost: " + estimate(budget, len(run.cases), judges)
            + f" \u00b7 model `{model_name}`"
        )

    job = st.session_state.get("ram_opt_job")
    if readonly and not job:
        st.info(
            "Read-only: every case passed, so there is nothing to optimize. "
            "You can still review the configuration above."
        )

    if job is None:
        can_run = (
            config is not None
            and decision is not None
            and not readonly
            and decision.needed
            and decision.supported
        )
        cols = st.columns([1, 1])
        if cols[0].button(
            "Run optimization",
            type="primary",
            key="ram_opt_run",
            disabled=not can_run,
        ):
            from bank_agent.optimize.runner import OptimizeJob

            new_job = OptimizeJob(
                set_id=run.eval_set_id,
                eval_config=config,
                budget=budget,
                run_id=run.run_id,
                criteria_label=", ".join(names),
                target=target,
                model=model_name,
                reasoning=reasoning,
                algorithm=algorithm,
                iterations=int(iterations),
                batch_size=int(batch_size),
                split=split,
            )
            st.session_state["ram_opt_job"] = new_job
            st.session_state["ram_opt_logs"] = []
            new_job.start()
            _rerun(in_dialog)
        if cols[1].button("Cancel", key="ram_opt_cancel"):
            _close(in_dialog)
        return

    logs = st.session_state.setdefault("ram_opt_logs", [])
    logs.extend(job.drain())

    if job.done:
        if job.error:
            st.error(job.error)
        else:
            metrics = (job.result or {}).get("metrics") or {}
            before = metrics.get("before_val") or {}
            after = metrics.get("after_val") or {}
            tokens_total = (metrics.get("tokens") or {}).get("total")
            first, second, third, fourth = st.columns(4)
            first.metric(
                "validation before",
                f"{before.get('average', 0):.2f}",
                f"{before.get('passed', 0)}/{before.get('total', 0)}",
            )
            second.metric(
                "validation after",
                f"{after.get('average', 0):.2f}",
                f"{after.get('passed', 0)}/{after.get('total', 0)}",
            )
            third.metric(
                "delta",
                f"{after.get('average', 0) - before.get('average', 0):+.2f}",
            )
            fourth.metric(
                "tokens used",
                f"{tokens_total:,}" if tokens_total else "n/a",
                help=(
                    "LLM tokens this optimization run spent: agent turns,"
                    " eval judges and GEPA reflection"
                ),
            )
            caption = _tokens_caption(metrics)
            if caption:
                st.caption(caption, help=_tokens_details(metrics))
    else:
        st.info("Optimizing… this runs in the background; keep the panel open.")

    st.code("\n".join(logs[-30:]) or "starting\u2026", language="text")

    if not job.done:
        time.sleep(0.8)
        _rerun(in_dialog)
        return

    if job.error:
        if st.button("Close", key="ram_opt_close_error"):
            st.session_state.pop("ram_opt_job", None)
            _close(in_dialog)
        return

    cols = st.columns([1.2, 1.2])
    if cols[0].button("Open comparison \u2192", type="primary", key="ram_opt_compare"):
        st.session_state["ram_opt_view"] = "compare"
        _rerun(in_dialog)
    if cols[1].button("New optimization", key="ram_opt_new"):
        # Back to the configuration form: a finished job must not block the
        # next optimization in the same browser session.
        st.session_state.pop("ram_opt_job", None)
        st.session_state.pop("ram_opt_logs", None)
        _rerun(in_dialog)


def _comparison(in_dialog: bool) -> None:
    """Original vs optimized prompt, before/after score, apply / restore."""
    from bank_agent.optimize import runner

    head, back_col, close_col = st.columns([5, 1.2, 0.8],
                                           vertical_alignment="center")
    head.markdown("**\U0001f3c6 Optimization result**")
    if back_col.button("\u2190 Back", key="ram_opt_back"):
        st.session_state["ram_opt_view"] = "config"
        _rerun(in_dialog)
    if close_col.button("\u2715", key="ram_opt_close_cmp", help="Close"):
        _close(in_dialog)

    archive_dir = st.session_state.get("ram_opt_archive_dir")
    shared_run_id = st.session_state.get("ram_opt_shared_run_id")
    metrics = None
    optimized = None
    if archive_dir:
        archived = runner.archived_results()
        metrics = next(
            (item for item in archived if item.get("archive_dir") == archive_dir),
            None,
        )
        optimized = runner.read_archived_instruction(archive_dir)
    elif shared_run_id:
        shared = runner.read_metrics()
        if shared and (
            shared.get("run_id") == shared_run_id
            or (not shared.get("run_id") and shared.get("set_id"))
        ):
            metrics = shared
            optimized = runner.read_instruction()
    if metrics is None:
        metrics = runner.read_metrics()
    if optimized is None:
        optimized = runner.read_instruction()
    original = runner.current_instruction()

    if not metrics or optimized is None:
        st.info("No optimization result yet - run an optimization first.")
        return

    if metrics.get("archive_dir"):
        st.caption("Saved result for this exact evaluation run.")

    before = metrics.get("before_val") or {}
    after = metrics.get("after_val") or {}
    tokens_total = (metrics.get("tokens") or {}).get("total")
    first, second, third, fourth = st.columns(4)
    first.metric(
        "validation before", f"{before.get('average', 0):.2f}",
        f"{before.get('passed', 0)}/{before.get('total', 0)}",
    )
    second.metric(
        "validation after", f"{after.get('average', 0):.2f}",
        f"{after.get('passed', 0)}/{after.get('total', 0)}",
    )
    third.metric(
        "delta", f"{after.get('average', 0) - before.get('average', 0):+.2f}"
    )
    fourth.metric(
        "tokens used",
        f"{tokens_total:,}" if tokens_total else "n/a",
        help=(
            "LLM tokens this optimization run spent: agent turns,"
            " eval judges and GEPA reflection"
        ),
    )
    optimizer_text = metrics.get("optimizer") or "optimizer"
    detail = (
        f"eval set `{metrics.get('set_id')}` \u00b7"
        f" optimizer `{optimizer_text}`"
    )
    if metrics.get("budget"):
        detail += f" \u00b7 budget {metrics.get('budget')}"
    detail += f" \u00b7 optimizer model `{metrics.get('optimizer_model')}`"
    st.caption(detail)
    token_caption = _tokens_caption(metrics)
    if token_caption:
        st.caption(token_caption, help=_tokens_details(metrics))

    if metrics.get("candidates"):
        with st.expander(f"Pareto candidates ({len(metrics['candidates'])})"):
            st.dataframe(metrics["candidates"], hide_index=True, width="stretch")

    st.markdown("**Prompt comparison**")
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("**Original Prompt**")
        st.caption(f"{len(original.splitlines())} lines \u00b7 {len(original)} chars")
        with st.container(height=320, border=True):
            st.code(original or "(empty)", language="text")
    with right:
        st.markdown("**Optimized Prompt**")
        st.caption(
            f"{len(optimized.splitlines())} lines \u00b7 {len(optimized)} chars"
        )
        with st.container(height=320, border=True):
            st.code(optimized or "(empty)", language="text")

    with st.expander("Unified diff (original \u2192 optimized)", expanded=False):
        diff = list(
            difflib.unified_diff(
                original.splitlines(),
                optimized.splitlines(),
                fromfile="intent_router_agent.py",
                tofile="optimized",
                lineterm="",
            )
        )
        st.caption("red `-` = original, green `+` = optimized")
        st.code("\n".join(diff) if diff else "(identical)", language="diff")

    st.divider()
    confirm = st.checkbox(
        "I understand this rewrites bank_agent/intent_router_agent.py "
        "(a timestamped backup is kept)",
        key="ram_opt_apply_confirm",
    )
    cols = st.columns([1.4, 1.4, 2])
    if cols[0].button(
        "Apply to agent", type="primary", key="ram_opt_apply", disabled=not confirm
    ):
        try:
            backup = runner.apply_optimized_instruction()
        except (ValueError, OSError) as exc:
            st.error("Could not apply: " + str(exc))
        else:
            st.success(
                "Applied. Backup: `"
                + os.path.basename(backup)
                + "` \u2014 restart the chat app; the next `adk eval` picks it up."
            )

    backups = runner.list_backups()
    if backups:
        if cols[1].button("Restore original", key="ram_opt_restore"):
            try:
                name = runner.restore_backup()
            except (ValueError, OSError) as exc:
                st.error("Could not restore: " + str(exc))
            else:
                st.success(f"Restored {name}")
        cols[2].caption(
            f"{len(backups)} backup(s) \u00b7 newest {os.path.basename(backups[0])}"
        )


