"""Runs one optimization job in a background thread and stores its artifacts.

Streamlit must never block on a multi-minute optimization, so ``OptimizeJob``
wraps the run in a thread and funnels log lines through a queue the panel drains
on each rerun.
"""

from __future__ import annotations

import glob
import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
from dataclasses import dataclass, field

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
OPTIMIZED_DIR = os.path.join(PROJECT_ROOT, "optimized")
RESULTS_DIR = os.path.join(OPTIMIZED_DIR, "results")
INSTRUCTION_FILE = os.path.join(OPTIMIZED_DIR, "instruction.txt")
METRICS_FILE = os.path.join(OPTIMIZED_DIR, "metrics.json")
GEPA_RESULT_FILE = os.path.join(OPTIMIZED_DIR, "gepa_result.json")
HISTORY_FILE = os.path.join(OPTIMIZED_DIR, "history.jsonl")
AGENT_SOURCE = os.path.join(
    PROJECT_ROOT, "bank_agent", "intent_router_agent.py"
)

_INSTRUCTION_RE = re.compile(
    r'INTENT_ROUTER_INSTRUCTION\s*=\s*""".*?"""', re.DOTALL
)


# --------------------------------------------------------------------------- #
# artifacts
# --------------------------------------------------------------------------- #
def _write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)


def _archive_result(run_id: str, instruction: str, metrics: dict,
                    gepa_result: dict) -> str:
    """Archives one optimization without overwriting older optimization results."""
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id or "optimization")
    # Multiple optimizations can target the same evaluation run. Give each
    # optimization its own folder so later runs never overwrite earlier results.
    archive_id = f"{safe_id}__{time.strftime('%Y%m%d_%H%M%S')}__{time.time_ns()}"
    folder = os.path.join(RESULTS_DIR, archive_id)
    os.makedirs(folder, exist_ok=False)
    with open(os.path.join(folder, "instruction.txt"), "w", encoding="utf-8") as handle:
        handle.write(instruction)
    _write_json(os.path.join(folder, "metrics.json"), metrics)
    _write_json(os.path.join(folder, "gepa_result.json"), gepa_result)
    return folder


def _patch_gepa_logging() -> None:
    """Makes GEPA's run log UTF-8 so non-cp1252 text cannot crash a run.

    GEPA opens ``run_dir/run_log.txt`` with the locale encoding (cp1252 on
    Windows) and tees ``sys.stdout`` into it, so logging a rewritten prompt
    containing characters such as ``\u2265`` (common in judge rubrics) raised
    ``UnicodeEncodeError`` mid-optimization. The patch is applied once per
    process and stays inside the gepa logging module.
    """
    from gepa.logging import logger as gepa_logger

    if getattr(gepa_logger.Logger, "_utf8_patched", False):
        return

    def _init(self, filename, mode="a"):
        self.file_handle = open(filename, mode, encoding="utf-8", errors="replace")
        self.file_handle_stderr = open(
            filename.replace("run_log.", "run_log_stderr."),
            mode,
            encoding="utf-8",
            errors="replace",
        )
        self.modified_sys = False

    def _write(self, obj):
        text = obj if isinstance(obj, str) else str(obj)
        for stream in self.files:
            try:
                stream.write(text)
            except UnicodeEncodeError:
                stream.write(text.encode("ascii", "replace").decode("ascii"))

    gepa_logger.Logger.__init__ = _init
    gepa_logger.Tee.write = _write
    gepa_logger.Logger._utf8_patched = True


def read_instruction() -> str | None:
    """Returns the saved optimized instruction, or ``None``."""
    if not os.path.exists(INSTRUCTION_FILE):
        return None
    with open(INSTRUCTION_FILE, encoding="utf-8") as handle:
        return handle.read()


def read_metrics() -> dict | None:
    """Returns ``optimized/metrics.json``, or ``None``."""
    if not os.path.exists(METRICS_FILE):
        return None
    with open(METRICS_FILE, encoding="utf-8") as handle:
        return json.load(handle)


def archived_results(run_id: str | None = None) -> list[dict]:
    """Returns archived optimization results, newest archive first."""
    if not os.path.isdir(RESULTS_DIR):
        return []
    results: list[dict] = []
    for folder in glob.glob(os.path.join(RESULTS_DIR, "*")):
        metrics_path = os.path.join(folder, "metrics.json")
        instruction_path = os.path.join(folder, "instruction.txt")
        if not os.path.isfile(metrics_path) or not os.path.isfile(instruction_path):
            continue
        try:
            with open(metrics_path, encoding="utf-8") as handle:
                metrics = json.load(handle)
        except (OSError, ValueError):
            continue
        if run_id and metrics.get("run_id") != run_id:
            continue
        metrics["archive_dir"] = folder
        metrics["instruction_path"] = instruction_path
        metrics["created_at"] = os.path.getmtime(metrics_path)
        results.append(metrics)
    return sorted(results, key=lambda item: item["created_at"], reverse=True)


def read_archived_instruction(archive_dir: str) -> str | None:
    """Reads one archived optimized prompt."""
    path = os.path.join(archive_dir, "instruction.txt")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def current_instruction() -> str:
    """The instruction currently written in ``intent_router_agent.py``.

    Parsed from the source instead of importing the agent, so the dashboard
    process never loads the ADK runtime / LiteLLM just to show a diff.
    """
    if not os.path.exists(AGENT_SOURCE):
        return ""
    with open(AGENT_SOURCE, encoding="utf-8") as handle:
        source = handle.read()
    match = re.search(
        r'INTENT_ROUTER_INSTRUCTION\s*=\s*"""(.*?)"""', source, re.DOTALL
    )
    return match.group(1) if match else ""


def _append_history(record: dict) -> None:
    os.makedirs(OPTIMIZED_DIR, exist_ok=True)
    with open(HISTORY_FILE, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def apply_optimized_instruction(text: str | None = None) -> str:
    """Patches ``intent_router_agent.py`` with the optimized prompt (with a backup).

    Returns the backup path so the caller can offer a one-click restore. The
    optimized text is also kept in ``optimized/instruction.txt``.
    """
    instruction = text if text is not None else read_instruction()
    if not instruction:
        raise ValueError("no optimized instruction to apply")
    if '"""' in instruction:
        raise ValueError(
            'the optimized instruction contains """ and cannot be embedded '
            "in a Python string literal"
        )

    os.makedirs(OPTIMIZED_DIR, exist_ok=True)
    with open(INSTRUCTION_FILE, "w", encoding="utf-8") as handle:
        handle.write(instruction)

    with open(AGENT_SOURCE, encoding="utf-8") as handle:
        source = handle.read()
    replacement = 'INTENT_ROUTER_INSTRUCTION = """' + instruction.strip() + '"""'
    patched, count = _INSTRUCTION_RE.subn(lambda _m: replacement, source, count=1)
    if count != 1:
        raise ValueError(
            "could not find INTENT_ROUTER_INSTRUCTION in intent_router_agent.py"
        )

    backup = AGENT_SOURCE + ".bak." + time.strftime("%Y%m%d-%H%M%S")
    shutil.copy2(AGENT_SOURCE, backup)
    with open(AGENT_SOURCE, "w", encoding="utf-8") as handle:
        handle.write(patched)
    return backup


def list_backups() -> list[str]:
    """Backups of intent_router_agent.py, newest first."""
    return sorted(glob.glob(AGENT_SOURCE + ".bak.*"), reverse=True)


def restore_backup(path: str | None = None) -> str:
    """Restores a backup of intent_router_agent.py (newest by default)."""
    backups = list_backups()
    target = path or (backups[0] if backups else "")
    if not target or not os.path.exists(target):
        raise ValueError("no backup of intent_router_agent.py found")
    shutil.copy2(target, AGENT_SOURCE)
    return os.path.basename(target)


# --------------------------------------------------------------------------- #
# the background job
# --------------------------------------------------------------------------- #
@dataclass
class OptimizeJob:
    """One background optimization run."""

    set_id: str
    eval_config: object
    budget: int
    run_id: str = ""
    criteria_label: str = ""
    target: str = "prompt"
    model: str | None = None
    reasoning: str = "medium"
    algorithm: str = "gepa"
    iterations: int = 5
    batch_size: int = 3
    split: bool = True
    queue: queue.Queue = field(default_factory=queue.Queue)
    thread: threading.Thread | None = None
    done: bool = False
    result: dict | None = None
    error: str | None = None

    def log(self, message: str) -> None:
        self.queue.put(str(message))

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            self.result = run_optimize(
                self.set_id,
                self.run_id,
                self.eval_config,
                self.budget,
                self.log,
                self.target,
                self.model,
                self.reasoning,
                self.algorithm,
                self.iterations,
                self.batch_size,
                self.split,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced in the panel
            self.error = f"{type(exc).__name__}: {exc}"
            self.log(self.error)
            self.log(traceback.format_exc())
        finally:
            self.done = True

    def drain(self) -> list[str]:
        """Returns the log lines produced since the last drain."""
        lines: list[str] = []
        while True:
            try:
                lines.append(self.queue.get_nowait())
            except queue.Empty:
                return lines


# --------------------------------------------------------------------------- #
# the optimization itself
# --------------------------------------------------------------------------- #
def _root_agent():
    from bank_agent.agent import root_agent

    return root_agent


def _score_payload(example_set: str, scores: dict[str, float]) -> dict:
    """The baseline/summary shape shared by a real score and a reused one."""
    passed = sum(1 for value in scores.values() if value >= 1.0)
    return {
        "example_set": example_set,
        "scores": scores,
        "passed": passed,
        "total": len(scores),
        "average": (sum(scores.values()) / len(scores)) if scores else 0.0,
    }


async def _score(sampler, example_set: str, agent=None) -> dict:
    target = agent if agent is not None else _root_agent()
    result = await sampler.sample_and_score(
        target, example_set=example_set, capture_full_eval_data=False
    )
    return _score_payload(example_set, dict(result.scores or {}))


def _find_stored_run(run_id: str):
    """Loads the stored eval run for ``run_id``, or returns ``None``."""
    if not run_id:
        return None
    from bank_agent.eval_results import history_dir, list_runs, load_run

    direct = os.path.join(history_dir(), run_id + ".evalset_result.json")
    if os.path.isfile(direct):
        try:
            run = load_run(direct)
            if run.run_id == run_id:
                return run
        except Exception:  # noqa: BLE001 - fall back to scanning the folder
            pass
    for run in list_runs():
        if run.run_id == run_id:
            return run
    return None


def _baseline_from_run(run, criteria_names, split: bool, set_id: str):
    """``(before_train, before_val)`` from a stored eval run, or ``None``.

    The stored run already scored the same original prompt with the same
    criteria, so its per-case verdicts are the optimizer's baseline - no second
    evaluation needed. Reuse is refused (``None`` -> re-score) when the run was
    graded with a different criteria set (e.g. ``response_match_score`` still
    included) or when a case of the set is missing from it.
    """
    if run is None:
        return None
    from bank_agent.optimize.configs import criteria_names_from_run
    from bank_agent.optimize.sampler import eval_case_ids, split_ids

    if set(criteria_names_from_run(run)) != set(criteria_names):
        return None
    verdicts = {
        case.eval_id: 1.0 if case.passed else 0.0 for case in run.cases
    }
    ids = eval_case_ids(set_id)
    if split:
        train_ids, validation_ids = split_ids(ids)
    else:
        train_ids = validation_ids = list(ids)
    if any(case_id not in verdicts for case_id in set(train_ids) | set(validation_ids)):
        return None
    return (
        _score_payload("train", {case_id: verdicts[case_id] for case_id in train_ids}),
        _score_payload(
            "validation",
            {case_id: verdicts[case_id] for case_id in validation_ids},
        ),
    )


class _LoggingSampler:
    """Sampler proxy that reports every batch in the Optimize panel log.

    The optimizers score batches in near-silence: their own log lines go to
    the Python logger, not to the panel queue, so a run looked frozen for the
    minutes a batch takes. This wrapper logs "scoring N case(s) ..." before and
    the pass count / duration after each ``sample_and_score`` call.
    """

    def __init__(self, sampler, log):
        self._sampler = sampler
        self._log = log

    def __getattr__(self, name: str):
        return getattr(self._sampler, name)

    async def sample_and_score(
        self,
        candidate,
        example_set: str = "validation",
        batch=None,
        capture_full_eval_data: bool = False,
    ):
        started = time.monotonic()
        label = "validation" if example_set == "validation" else "train"
        count = len(batch) if batch else "all"
        self._log(f"scoring {count} {label} case(s) ...")
        try:
            result = await self._sampler.sample_and_score(
                candidate,
                example_set=example_set,
                batch=batch,
                capture_full_eval_data=capture_full_eval_data,
            )
        except Exception as exc:  # noqa: BLE001 - logged here, re-raised below
            self._log(
                f"  scoring failed after {time.monotonic() - started:.0f}s: {exc}"
            )
            raise
        scores = dict(getattr(result, "scores", None) or {})
        passed = sum(1 for value in scores.values() if value >= 1.0)
        self._log(
            f"  -> {passed}/{len(scores)} {label} case(s) passed"
            f" in {time.monotonic() - started:.0f}s"
        )
        return result


def run_optimize(set_id: str, run_id: str, eval_config, budget: int, log,
                 target: str = "prompt", model: str | None = None,
                 reasoning: str = "medium", algorithm: str = "gepa",
                 iterations: int = 5, batch_size: int = 3,
                 split: bool = True) -> dict:
    """Optimizes the intent router prompt on ``set_id`` and stores the artifacts.

    ``eval_config`` is the ADK EvalConfig the run was graded with, so the
    optimizer optimizes against exactly those criteria. ``target`` comes from
    the router: ``prompt`` (root instruction) or ``skills`` (prompt + skills).
    ``model`` / ``reasoning`` come from the configuration panel.
    ``algorithm`` picks the optimizer: ``gepa`` (default) or ``simple`` (ADK's
    ``SimplePromptOptimizer``: root prompt only, ``iterations`` rewrite rounds
    of ``batch_size`` cases each). ``split`` holds every third case out for
    validation; ``False`` uses all cases for train and validation (ADK's own
    default when only the train set is given).
    """
    from bank_agent.optimize.configs import (
        GEPA_RUN_DIR,
        build_optimizer,
        optimizer_eval_config,
    )
    from bank_agent.optimize.sampler import build_sampler
    from bank_agent.optimize import usage as token_usage
    from bank_agent.async_run import run_sync

    simple = algorithm == "simple"
    criteria_names = list(getattr(eval_config, "criteria", {}))
    # Fresh folder per run: GEPA resumes from an existing run_dir (reusing its
    # cached evaluations and already-spent metric calls), so one shared folder
    # made a new run stop immediately with the old recommendation.
    run_dir = os.path.join(
        GEPA_RUN_DIR, "run_" + time.strftime("%Y%m%d_%H%M%S")
    )
    optimizer, config = build_optimizer(
        target, budget, model, reasoning, run_dir,
        algorithm=algorithm, iterations=iterations, batch_size=batch_size,
    )
    _patch_gepa_logging()
    scoring_config = optimizer_eval_config(eval_config)
    scoring_names = list(getattr(scoring_config, "criteria", {}))
    skipped = [name for name in criteria_names if name not in scoring_names]

    async def _run(usage) -> dict:
        sampler = _LoggingSampler(
            build_sampler(set_id, scoring_config, split=split), log
        )
        log(
            f"eval set: {set_id} | budget: {budget}"
            f" | optimizer: {type(optimizer).__name__}"
            f" | optimizer_model: {config.optimizer_model}"
            + (
                f" | iterations: {iterations} | batch_size: {batch_size}"
                if simple
                else ""
            )
            + (
                ""
                if split
                else " | no held-out split: all cases are train + validation"
            )
        )
        log("criteria (from the evaluated run): " + ", ".join(criteria_names))
        if skipped:
            log("not scored by the optimizer: " + ", ".join(skipped))

        # The eval run already scored the original prompt with the same
        # criteria: reuse its per-case verdicts as the baseline instead of
        # paying for a second evaluation (see _baseline_from_run).
        baseline_source = "stored_run"
        stored_baseline = _baseline_from_run(
            _find_stored_run(run_id), scoring_names, split, set_id
        )
        if stored_baseline is not None:
            before_train, before_val = stored_baseline
            log("baseline: reused the stored eval run (no re-scoring)")
        else:
            baseline_source = "rescored"
            before_train = await _score(sampler, "train")
            before_val = await _score(sampler, "validation")
            log("baseline: re-scored (stored run missing or criteria differ)")
        log(
            f"baseline: train {before_train['passed']}/{before_train['total']}"
            f" ({before_train['average']:.2f}) | val {before_val['passed']}/"
            f"{before_val['total']} ({before_val['average']:.2f})"
        )
        if before_val["total"] <= 1:
            log("warning: fewer than 2 validation cases - weak signal")

        log(
            "running SimplePromptOptimizer (rewrite -> score, repeat)..."
            if simple
            else "running GEPA (evaluate -> reflect -> rewrite, repeat)..."
        )
        result = await optimizer.optimize(_root_agent(), sampler)

        agents = list(result.optimized_agents)
        if not agents:
            raise ValueError("the optimizer returned no candidate")
        gepa_result = dict(getattr(result, "gepa_result", None) or {})
        if simple:
            # SimplePromptOptimizer returns one candidate: the best prompt
            # found, or the untouched seed when no rewrite scored strictly
            # better. There is no Pareto front to choose from.
            best_idx = 0
            gepa_result.setdefault("optimizer", type(optimizer).__name__)
            gepa_result["best_idx"] = best_idx
        else:
            best_idx = gepa_result.get("best_idx")
            if best_idx is None:
                raise ValueError("GEPA did not report a best candidate")
            scores = [candidate.overall_score for candidate in agents]
            if scores:
                top = max(scores)
                tied = [
                    index for index, score in enumerate(scores) if score >= top
                ]
                if len(tied) > 1:
                    # GEPA keeps the seed (lowest index) when a rewrite only
                    # ties it. Show the newest candidate with the same best
                    # score instead of the unchanged seed prompt.
                    log(
                        f"candidates {tied} tied on validation score {top}"
                        f" - showing the newest (#{tied[-1]})."
                    )
                    best_idx = tied[-1]
            gepa_result["best_idx"] = best_idx
        best = agents[best_idx]
        log(f"best candidate #{best_idx} (validation score {best.overall_score})")

        after_val = await _score(sampler, "validation", best.optimized_agent)
        log(
            f"optimized: val {after_val['passed']}/{after_val['total']}"
            f" ({after_val['average']:.2f})"
        )

        # Every LLM call of the run (agent turns, eval judges, optimizer
        # reflection) went through the tracked model wrapper; report the cost.
        tokens = usage.as_dict()
        log(
            f"tokens: {tokens['total']:,} total over {tokens['calls']} LLM calls"
            + "".join(
                f" | {name} {bucket['total']:,}"
                for name, bucket in tokens["by_phase"].items()
            )
        )

        os.makedirs(OPTIMIZED_DIR, exist_ok=True)
        with open(INSTRUCTION_FILE, "w", encoding="utf-8") as handle:
            handle.write(best.optimized_agent.instruction)
        _write_json(GEPA_RESULT_FILE, gepa_result)

        metrics = {
            "set_id": set_id,
            "run_id": run_id,
            "criteria": criteria_names,
            "scored_criteria": scoring_names,
            "run_dir": run_dir,
            "budget": budget,
            "optimizer": type(optimizer).__name__,
            "algorithm": algorithm,
            "split": split,
            "target": target,
            "optimizer_model": config.optimizer_model,
            "before_train": before_train,
            "before_val": before_val,
            "baseline_source": baseline_source,
            "after_val": after_val,
            "candidates": [
                {"index": index, "score": candidate.overall_score}
                for index, candidate in enumerate(agents)
            ],
            "tokens": tokens,
        }
        archive_dir = _archive_result(
            run_id, best.optimized_agent.instruction, metrics, gepa_result
        )
        metrics["archive_dir"] = archive_dir
        _write_json(METRICS_FILE, metrics)
        _append_history({
            "timestamp": time.time(),
            "run_id": run_id,
            "set_id": set_id,
            "criteria": criteria_names,
            "budget": budget,
            "optimizer": type(optimizer).__name__,
            "algorithm": algorithm,
            "split": split,
            "target": target,
            "baseline_source": baseline_source,
            "before_val": before_val["average"],
            "after_val": after_val["average"],
            "candidates": len(agents),
            "tokens_total": tokens["total"],
        })
        log(f"saved {INSTRUCTION_FILE}")
        return {
            "instruction": best.optimized_agent.instruction,
            "metrics": metrics,
            "best_idx": best_idx,
        }

    with token_usage.track_usage() as tracker:
        return run_sync(_run(tracker))

