"""Command line entry point for online evaluation.

The dashboard shells out to this module so that the ~1 GB
``google-cloud-aiplatform`` import that comes with ``google.adk.evaluation``
stays in a short-lived subprocess instead of the Streamlit process.

Usage::

    python -m bank_agent.online_cli score --case case_... --case case_... \\
        --criteria rubric_based_final_response_quality_v1,hallucinations_v1
    python -m bank_agent.online_cli capture --session s-1a2b3c4d --note "demo"
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bank_agent.online_cli")
    sub = parser.add_subparsers(dest="command", required=True)

    score = sub.add_parser("score", help="score captured cases")
    score.add_argument("--case", action="append", default=[], help="case id (repeatable)")
    score.add_argument("--criteria", default="", help="comma separated criterion names")
    score.add_argument("--note", default="")

    capture = sub.add_parser("capture", help="capture a stored session as a case")
    capture.add_argument("--session", required=True)
    capture.add_argument("--user", default="")
    capture.add_argument("--note", default="")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    if args.command == "capture":
        from bank_agent import online_cases

        user = args.user or online_cases.DEFAULT_USER
        path = online_cases.capture_session(user, args.session, args.note)
        print(json.dumps({"ok": True, "path": path}))
        return 0

    from bank_agent import online_eval

    criteria = [item.strip() for item in args.criteria.split(",") if item.strip()]
    try:
        path = online_eval.run_online_eval(args.case, criteria, args.note)
    except Exception as exc:  # noqa: BLE001 - report it to the caller as JSON
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps({"ok": True, "path": path}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
