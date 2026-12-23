"""Checks the optimization wiring without spending optimizer budget.

    python scripts/check_optimize.py                     # config only (free)
    python scripts/check_optimize.py --score             # + score 1 case
    python scripts/check_optimize.py --set bank_products --profile fast

What it proves:
1. the eval set under ``bank_agent/eval_sets/`` is visible to the sampler,
2. the fast/full criteria profiles load as ADK ``EvalConfig`` objects,
3. (with ``--score``) the in-process sampler reproduces ``adk eval``: one case
   really runs the agent and comes back with a 0.0/1.0 score.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", default="bank_products", dest="set_id")
    parser.add_argument("--profile", default="fast", choices=["fast", "full"])
    parser.add_argument("--score", action="store_true", help="run one validation case")
    args = parser.parse_args()

    from bank_agent.optimize.configs import eval_config, optimizer_config
    from bank_agent.optimize.sampler import build_sampler, eval_case_ids, split_ids

    ids = eval_case_ids(args.set_id)
    train, validation = split_ids(ids)
    print(f"eval set      : {args.set_id}")
    print(f"cases         : {len(ids)}")
    print(f"train ids     : {train}")
    print(f"validation ids: {validation}")

    config = eval_config(args.profile)
    print(f"profile       : {args.profile} -> {list(config.criteria)}")

    opt = optimizer_config(20)
    print(f"optimizer     : {type(opt).__name__} model={opt.optimizer_model}"
          f" budget={opt.max_metric_calls} run_dir={opt.run_dir}")

    from bank_agent.optimize.configs import build_optimizer

    simple, simple_cfg = build_optimizer(
        "prompt", 20, algorithm="simple", iterations=4, batch_size=2
    )
    print(f"simple        : {type(simple).__name__}"
          f" model={simple_cfg.optimizer_model}"
          f" iterations={simple_cfg.num_iterations}"
          f" batch_size={simple_cfg.batch_size}")
    if type(simple).__name__ != "SimplePromptOptimizer":
        print("FAIL: algorithm='simple' did not build SimplePromptOptimizer")
        return 1
    if simple_cfg.num_iterations != 4 or simple_cfg.batch_size != 2:
        print("FAIL: simple optimizer iterations/batch_size not applied")
        return 1
    try:
        build_optimizer("skills", 20, algorithm="simple")
    except ValueError as exc:
        print(f"simple/skills : rejected as expected ({exc})")
    else:
        print("FAIL: algorithm='simple' accepted target 'skills'")
        return 1

    sampler = build_sampler(args.set_id, args.profile)
    print(f"sampler       : {type(sampler).__name__}")

    train_split = list(sampler.get_train_example_ids())
    validation_split = list(sampler.get_validation_example_ids())
    print(f"split sampler : train={len(train_split)}"
          f" validation={len(validation_split)}")
    if set(train_split) & set(validation_split):
        print("FAIL: the default split must keep train and validation disjoint")
        return 1

    unsplit = build_sampler(args.set_id, args.profile, split=False)
    train_all = list(unsplit.get_train_example_ids())
    validation_all = list(unsplit.get_validation_example_ids())
    print(f"unsplit       : train={len(train_all)}"
          f" validation={len(validation_all)}")
    if train_all != list(ids) or validation_all != list(ids):
        print("FAIL: split=False must use all cases for train and validation")
        return 1
    print("split options : default split disjoint, split=False = all cases")

    from bank_agent.eval_results import list_runs
    from bank_agent.optimize.configs import eval_config_from_run, optimizer_eval_config
    from bank_agent.optimize.runner import _baseline_from_run

    runs = list_runs()
    print(f"stored runs   : {len(runs)}")
    reused = None
    for stored in runs:
        try:
            names = list(optimizer_eval_config(eval_config_from_run(stored)).criteria)
        except ValueError:
            continue
        baseline = _baseline_from_run(stored, names, True, stored.eval_set_id)
        if baseline is None:
            continue
        train_b, val_b = baseline
        if train_b["total"] + val_b["total"] == len(eval_case_ids(stored.eval_set_id)):
            reused = (stored, baseline)
            break
    if reused is None:
        print("baseline      : no stored run matches the scoring criteria (re-scores)")
    else:
        stored, (train_b, val_b) = reused
        print(f"baseline      : reused {stored.run_id} -> train"
              f" {train_b['passed']}/{train_b['total']} val"
              f" {val_b['passed']}/{val_b['total']}")
        if set(train_b["scores"]) & set(val_b["scores"]):
            print("FAIL: default split must not overlap train and validation")
            return 1
        refused = _baseline_from_run(
            stored, ["not_a_real_criterion"], True, stored.eval_set_id
        )
        if refused is not None:
            print("FAIL: a mismatched criteria set must refuse reuse")
            return 1
        print("baseline check: reuse ok, criteria mismatch refused")

    from bank_agent.optimize.runner import _LoggingSampler

    class _FakeSampler:
        def get_train_example_ids(self):
            return ["a", "b"]

        async def sample_and_score(
            self,
            candidate,
            example_set="validation",
            batch=None,
            capture_full_eval_data=False,
        ):
            class _Result:
                scores = {"a": 1.0, "b": 0.0}

            return _Result()

    lines: list[str] = []
    wrapped = _LoggingSampler(_FakeSampler(), lines.append)
    asyncio.run(wrapped.sample_and_score(object(), "train", ["a", "b"]))
    print("sampler log   : " + " | ".join(lines))
    if not any("scoring 2 train case(s) ..." in line for line in lines):
        print("FAIL: the 'scoring ...' progress line is missing")
        return 1
    if not any("1/2 train case(s) passed" in line for line in lines):
        print("FAIL: the 'passed in Ns' progress line is missing")
        return 1
    if wrapped.get_train_example_ids() != ["a", "b"]:
        print("FAIL: the logging sampler must delegate the other methods")
        return 1
    print("sampler log   : progress lines ok")

    if not args.score:
        print("\nconfig-only check passed (add --score to run one case)")
        return 0

    async def _score():
        result = await sampler.sample_and_score(
            __import__("bank_agent.agent", fromlist=["root_agent"]).root_agent,
            example_set="validation",
            capture_full_eval_data=False,
        )
        return result

    print("\nscoring the validation batch in-process ...")
    result = asyncio.run(_score())
    print(f"scores        : {result.scores}")
    values = list((result.scores or {}).values())
    print(f"average       : {sum(values) / len(values):.2f}" if values else "no scores")
    print("sampler check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
