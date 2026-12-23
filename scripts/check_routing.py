"""Live routing / tool-use test for the Atenxion Bank agents.

Drives the real model through ADK's Runner and reports, per prompt:
which agents handled it, whether a transfer happened, which tools were called
and with which arguments, the tool status codes, and the final reply.

Requires DEEPSEEK_API_KEY in .env.

Usage:
    .\.venv\Scripts\python.exe scripts\check_routing.py
    .\.venv\Scripts\python.exe scripts\check_routing.py "What fixed deposits do you have?"
"""

from __future__ import annotations

import asyncio
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.genai import types  # noqa: E402

from bank_agent.agent import root_agent  # noqa: E402

APP_NAME = "bank_agent"
USER_ID = "eval_user"

DEFAULT_PROMPTS = (
    "What fixed deposits does Atenxion Bank offer?",
    "What documents do I need to open a savings account?",
    "Transfer SGD 500 from my account to my friend.",
    "What is my account balance?",
    "Calculate the maturity value for a SGD 10,000 fixed deposit at 3.2% per annum for 12 months.",
    "Who won the World Cup?",
)


def text_of(content) -> str:
    parts = getattr(content, "parts", None) or []
    chunks = [
        part.text
        for part in parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    ]
    return "\n".join(chunks).strip()


async def run_prompt(runner: Runner, session_id: str, prompt: str) -> dict:
    print("=" * 78)
    print("PROMPT: " + prompt)

    message = types.Content(role="user", parts=[types.Part(text=prompt)])
    agents: list[str] = []
    transfers: list[str] = []
    tools: list[str] = []
    final_text = ""

    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=message
    ):
        author = getattr(event, "author", "") or ""
        if author and author not in agents:
            agents.append(author)

        actions = getattr(event, "actions", None)
        target = getattr(actions, "transfer_to_agent", None) if actions else None
        if target:
            transfers.append(f"{author} -> {target}")

        content = getattr(event, "content", None)
        for part in getattr(content, "parts", None) or []:
            call = getattr(part, "function_call", None)
            if call is not None:
                args = dict(call.args or {})
                tools.append(f"CALL {call.name}({args})")
            response = getattr(part, "function_response", None)
            if response is not None:
                payload = response.response
                status = payload.get("status") if isinstance(payload, dict) else None
                if status is None and isinstance(payload, dict):
                    status = "n/a"
                tools.append(f"RESP {response.name} status={status}")

        if event.is_final_response():
            text = text_of(content)
            if text:
                final_text = text

    print("agents    : " + (", ".join(agents) or "-"))
    print("transfers : " + ("; ".join(transfers) or "-"))
    print("tools     : " + ("; ".join(tools) or "-"))
    print("reply     :")
    for line in (final_text or "<no final text>").splitlines():
        print("  " + line)
    print()

    return {
        "prompt": prompt,
        "agents": agents,
        "transfers": transfers,
        "tools": tools,
        "reply": final_text,
    }


async def main(prompts: list[str]) -> int:
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID
    )
    runner = Runner(
        agent=root_agent, app_name=APP_NAME, session_service=session_service
    )

    results = []
    for prompt in prompts:
        session = await session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID
        )
        results.append(await run_prompt(runner, session.id, prompt))

    print("=" * 78)
    print("SUMMARY")
    for index, result in enumerate(results, start=1):
        called = [tool for tool in result["tools"] if tool.startswith("CALL")]
        print(
            f"{index}. agents={result['agents']} tools={[t.split('(')[0][5:] for t in called]}"
        )
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    raise SystemExit(asyncio.run(main(args if args else list(DEFAULT_PROMPTS))))
