"""Smoke-test the tool contract used by the Products Info Agent.

Runs without an API key: it calls the tools the agent is given and prints the
result shape the model will see.

Usage:
    .\.venv\Scripts\python.exe scripts\check_rag_tool.py
"""

from __future__ import annotations

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bank_agent.fd_calculator import atenxion_bank_fd_calculator  # noqa: E402
from bank_agent.rag.rag_tool import search_bank_knowledge  # noqa: E402


def main() -> int:
    print("=== search_bank_knowledge: normal query ===")
    result = search_bank_knowledge("What fixed deposits are available?")
    summary = {key: value for key, value in result.items() if key != "results"}
    print(json.dumps(summary, indent=2))
    print("results returned:", len(result.get("results", [])))

    print()
    print("=== search_bank_knowledge: empty query ===")
    print(json.dumps(search_bank_knowledge("   "), indent=2))

    print()
    print("=== atenxion_bank_fd_calculator: 10,000 SGD @ 3.2% for 12 months ===")
    print(json.dumps(atenxion_bank_fd_calculator(10000, 3.2, 12), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
