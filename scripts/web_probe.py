"""Drive the running `adk web` server over HTTP and report what happened.

This is the same code path the browser UI uses (/run_sse), so it proves the
adk web deployment works, not just the in-process Runner.

Usage:
    .\.venv\Scripts\python.exe scripts\web_probe.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import requests

BASE = os.getenv("ADK_WEB_URL", "http://127.0.0.1:8000")
APP = "bank_agent"
USER = "webprobe"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web-probe.out")

PROMPTS = [
    "What fixed deposits does Atenxion Bank offer?",
    "What documents do I need to open a savings account?",
    "Transfer SGD 500 from my account to my friend.",
    "What is my account balance?",
    "Calculate the maturity value for a SGD 10,000 fixed deposit at 3.2% per annum for 12 months.",
    "Who won the World Cup?",
]


def log(handle, text=""):
    handle.write(text + "\n")
    handle.flush()


def new_session(index: int) -> str:
    session_id = f"probe{index}_{int(time.time() * 1000)}"
    response = requests.post(
        f"{BASE}/apps/{APP}/users/{USER}/sessions/{session_id}", json={}, timeout=30
    )
    response.raise_for_status()
    return session_id


def run_prompt(session_id: str, text: str) -> list[dict]:
    payload = {
        "app_name": APP,
        "user_id": USER,
        "session_id": session_id,
        "new_message": {"role": "user", "parts": [{"text": text}]},
        "streaming": False,
    }
    events = []
    with requests.post(
        f"{BASE}/run_sse",
        json=payload,
        stream=True,
        timeout=240,
        headers={"Accept": "text/event-stream"},
    ) as response:
        response.raise_for_status()
        for raw in response.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data: "):
                continue
            try:
                events.append(json.loads(raw[6:]))
            except json.JSONDecodeError:
                continue
    return events


def summarise(events: list[dict]) -> dict:
    agents, transfers, tools, reply = [], [], [], ""
    for event in events:
        author = event.get("author")
        if author and author not in agents:
            agents.append(author)
        target = (event.get("actions") or {}).get("transferToAgent")
        if target:
            transfers.append(f"{author} -> {target}")
        for part in (event.get("content") or {}).get("parts") or []:
            if part.get("functionCall"):
                call = part["functionCall"]
                tools.append(f"CALL {call.get('name')}({json.dumps(call.get('args') or {})})")
            elif part.get("functionResponse"):
                resp = part["functionResponse"]
                body = resp.get("response") or {}
                status = body.get("status") if isinstance(body, dict) else None
                count = len(body.get("results") or []) if isinstance(body, dict) else 0
                tools.append(f"RESP {resp.get('name')} status={status} results={count}")
        if event.get("partial"):
            continue
        text = "".join(
            part.get("text", "")
            for part in (event.get("content") or {}).get("parts") or []
            if part.get("text") and not part.get("thought")
        ).strip()
        if text:
            reply = text
    return {"agents": agents, "transfers": transfers, "tools": tools, "reply": reply}


def main() -> int:
    with open(OUT, "w", encoding="utf-8") as handle:
        log(handle, f"adk web probe against {BASE}")
        log(handle, f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        for index, prompt in enumerate(PROMPTS, start=1):
            log(handle, "")
            log(handle, "=" * 78)
            log(handle, f"PROMPT {index}: {prompt}")
            try:
                session_id = new_session(index)
                events = run_prompt(session_id, prompt)
                result = summarise(events)
            except Exception as exc:  # noqa: BLE001 - report and continue
                log(handle, f"ERROR: {exc!r}")
                continue
            log(handle, "agents    : " + (", ".join(result["agents"]) or "-"))
            log(handle, "transfers : " + ("; ".join(result["transfers"]) or "-"))
            for tool in result["tools"]:
                log(handle, "tool      : " + tool)
            if not result["tools"]:
                log(handle, "tools     : -")
            log(handle, "reply     :")
            for line in (result["reply"] or "<no reply>").splitlines():
                log(handle, "  " + line)
        log(handle, "")
        log(handle, "DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
