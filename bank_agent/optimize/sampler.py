"""Sampler for the bank agent: ADK's LocalEvalSampler over bank_agent/eval_sets.

Two things differ from the stock setup:

* the eval sets live in ``bank_agent/eval_sets/`` while ``LocalEvalSetsManager``
  looks in ``<agents_dir>/<app_name>/`` - hence ``EvalSetsDirManager``;
* the optimizer is never allowed to learn and be graded on the same cases, so
  the case ids are split deterministically: every third case is held out for
  validation (with a safe fallback for tiny sets).
"""

from __future__ import annotations

import os

APP_NAME = "bank_agent"
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
EVAL_SETS_SUBDIR = "eval_sets"


class EvalSetsDirManager:
    """Minimal EvalSetsManager that reads ``bank_agent/eval_sets/<id>.evalset.json``.

    Only the two methods ``LocalEvalSampler`` actually calls are implemented, so
    this stays a duck-typed stand-in rather than a subclass that could drift
    with ADK internals.
    """

    def __init__(self, agents_dir: str = PROJECT_ROOT):
        self._agents_dir = agents_dir

    def _path(self, eval_set_id: str) -> str:
        return os.path.join(
            self._agents_dir, APP_NAME, EVAL_SETS_SUBDIR, eval_set_id + ".evalset.json"
        )

    def get_eval_set(self, app_name: str, eval_set_id: str):
        """Loads one eval set (``None`` when the file does not exist)."""
        from google.adk.evaluation.local_eval_sets_manager import (
            load_eval_set_from_file,
        )

        path = self._path(eval_set_id)
        if not os.path.exists(path):
            return None
        return load_eval_set_from_file(path, eval_set_id)

    def get_eval_case(self, app_name: str, eval_set_id: str, eval_case_id: str):
        """Returns one eval case, used by the sampler to build the traces."""
        eval_set = self.get_eval_set(app_name, eval_set_id)
        if eval_set is None:
            return None
        for eval_case in eval_set.eval_cases:
            if eval_case.eval_id == eval_case_id:
                return eval_case
        return None


def eval_case_ids(set_id: str) -> list[str]:
    """Returns the case ids of a stored eval set, in file order."""
    eval_set = EvalSetsDirManager().get_eval_set(APP_NAME, set_id)
    if eval_set is None:
        raise FileNotFoundError(
            f"eval set '{set_id}' not found in bank_agent/{EVAL_SETS_SUBDIR}"
        )
    return [case.eval_id for case in eval_set.eval_cases]


def split_ids(ids: list[str]) -> tuple[list[str], list[str]]:
    """Deterministic train/validation split.

    Every third case is held out. Sets too small to split (1-2 cases) are used
    for both, and the UI says so - the score is then optimistic and only useful
    as a relative signal.
    """
    if len(ids) < 3:
        return list(ids), list(ids)
    validation = ids[::3]
    held = set(validation)
    train = [case_id for case_id in ids if case_id not in held]
    if not train:
        return list(ids), list(ids)
    return train, validation


def build_sampler(set_id: str, config=None, split: bool = True):
    """Builds the ``LocalEvalSampler`` the optimizer will call.

    ``config`` is an ADK ``EvalConfig`` (normally built from the run being
    optimized: ``configs.eval_config_from_run``). A plain string is accepted for
    convenience and treated as a profile name.

    ``split`` keeps the deterministic held-out split (every third case is
    validation). ``split=False`` leaves the case ids out of the config, so ADK
    uses all cases of the set for both train and validation - its own default
    when only ``train_eval_set`` is given.
    """
    from google.adk.optimization.local_eval_sampler import LocalEvalSampler
    from google.adk.optimization.local_eval_sampler import LocalEvalSamplerConfig

    from bank_agent.optimize.configs import eval_config as build_eval_config

    if config is None or isinstance(config, str):
        config = build_eval_config(config or "fast")

    if split:
        train_ids, validation_ids = split_ids(eval_case_ids(set_id))
        sampler_config = LocalEvalSamplerConfig(
            eval_config=config,
            app_name=APP_NAME,
            train_eval_set=set_id,
            train_eval_case_ids=train_ids,
            validation_eval_set=set_id,
            validation_eval_case_ids=validation_ids,
        )
    else:
        sampler_config = LocalEvalSamplerConfig(
            eval_config=config,
            app_name=APP_NAME,
            train_eval_set=set_id,
        )
    return LocalEvalSampler(sampler_config, EvalSetsDirManager())
