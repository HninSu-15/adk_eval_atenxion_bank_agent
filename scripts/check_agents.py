"""Offline sanity check for the Atenxion Bank agent workflow.

Prints the agent tree and the exact tool declarations the model will see.
No API key is required: nothing is sent to the model.

Usage:
    .\.venv\Scripts\python.exe scripts\check_agents.py
"""

from __future__ import annotations

import inspect
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bank_agent.agent import root_agent  # noqa: E402


def tool_name(tool) -> str:
    """Returns the name ADK uses for a tool (FunctionTool or plain function)."""
    return getattr(tool, "name", None) or getattr(tool, "__name__", repr(tool))


def tool_doc(tool) -> str:
    """Returns the description ADK sends to the model for a tool."""
    doc = getattr(tool, "description", None) or getattr(tool, "__doc__", "") or ""
    return doc.strip()


def describe_tool(tool, indent: int) -> None:
    pad = " " * indent
    print(f"{pad}tool: {tool_name(tool)}")
    doc = tool_doc(tool)
    if doc:
        print(f"{pad}  desc : {doc.splitlines()[0]}")
    func = getattr(tool, "func", None) or (tool if callable(tool) else None)
    if func is not None:
        try:
            print(f"{pad}  args : {inspect.signature(func)}")
        except (TypeError, ValueError):
            print(f"{pad}  args : <unavailable>")


def describe_agent(agent, indent: int = 0) -> None:
    pad = " " * indent
    print(f"{pad}{agent.name}  [{type(agent).__name__}]")
    print(f"{pad}  description: {agent.description!r}")
    print(f"{pad}  mode       : {getattr(agent, 'mode', None)!r}")
    model = getattr(agent, "model", None)
    model_name = getattr(model, "model", model)
    if model_name:
        print(f"{pad}  model      : {model_name}")
    extra = getattr(model, "_additional_args", None)
    if extra:
        print(f"{pad}  model args : {extra}")
    for tool in getattr(agent, "tools", []) or []:
        describe_tool(tool, indent + 2)
    for sub_agent in getattr(agent, "sub_agents", []) or []:
        describe_agent(sub_agent, indent + 2)


def main() -> int:
    print("=== Atenxion Bank agent tree ===")
    describe_agent(root_agent)
    print()
    print("=== Summary ===")
    print(f"router sub_agents    : {[a.name for a in root_agent.sub_agents]}")
    print(f"router instruction   : {len(getattr(root_agent, 'instruction', '') or '')} chars")
    products = root_agent.sub_agents[0]
    print(f"products tools       : {[tool_name(t) for t in products.tools]}")
    print(f"products instruction : {len(getattr(products, 'instruction', '') or '')} chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
