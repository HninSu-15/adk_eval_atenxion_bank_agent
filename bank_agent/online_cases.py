"""Storage layer for online (live-run) evaluation - import-light on purpose.

The dashboard imports this module, so nothing here may import
``google.adk.evaluation`` (that package pulls ``google-cloud-aiplatform``, about
1 GB). Captures keep the **raw session events** as JSON; converting them into ADK
``Invocation`` objects and scoring them happens in ``bank_agent.online_eval``,
which runs in a subprocess (``python -m bank_agent.online_cli score``).

Layout::

    data/online_eval/cases/case_<session>_<ts>.json    captured conversation
    data/online_eval/results/online_<ts>.json          scores for one run
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import os
import re
import sqlite3
from datetime import datetime
from typing import Any

from dotenv import load_dotenv

from .eval_criteria import FRIENDLY_NAMES as MANUAL_LABELS

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

ONLINE_ROOT = os.path.join(PROJECT_ROOT, "data", "online_eval")
CASES_DIR = os.path.join(ONLINE_ROOT, "cases")
RESULTS_DIR = os.path.join(ONLINE_ROOT, "results")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "bank_agent", "online_eval_config.json")

APP_NAME = os.getenv("ADK_WEB_APP_NAME", "bank_agent")
DEFAULT_USER = os.getenv("ADK_USER_ID", "streamlit-user")
SESSION_DB = os.getenv(
    "ADK_SESSION_DB", os.path.join(PROJECT_ROOT, "data", "sessions.db")
)

# Same display names as the manual (offline) evaluation page, so one criterion
# is called the same thing in both tabs.
FRIENDLY_NAMES = dict(MANUAL_LABELS)

# Criteria that need a golden answer, so they cannot score a live run.
REFERENCE_ONLY = (
    "tool_trajectory_avg_score",
    "response_match_score",
    "final_response_match_v2",
)


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def load_config(path: str = CONFIG_PATH) -> dict[str, Any]:
    """Loads the online eval criteria config."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _num_samples(block: dict[str, Any]) -> int:
    options = (block or {}).get("judge_model_options") or {}
    return int(options.get("num_samples", 1) or 1)


def criteria_catalog(path: str = CONFIG_PATH) -> list[dict[str, Any]]:
    """Returns every online criterion with its display name and cost."""
    criteria = load_config(path).get("criteria") or {}
    rows = []
    for name, block in criteria.items():
        samples = _num_samples(block)
        rows.append(
            {
                "name": name,
                "label": FRIENDLY_NAMES.get(name, name),
                "threshold": (block or {}).get("threshold"),
                "samples": samples,
                "rubrics": len((block or {}).get("rubrics") or []),
                "reference_only": name in REFERENCE_ONLY,
            }
        )
    for name in REFERENCE_ONLY:
        if name in criteria:
            continue
        rows.append(
            {
                "name": name,
                "label": FRIENDLY_NAMES.get(name, name),
                "threshold": None,
                "samples": 0,
                "rubrics": 0,
                "reference_only": True,
            }
        )
    return rows


def selectable(path: str = CONFIG_PATH) -> list[dict[str, Any]]:
    """Returns the criteria a live run can actually be scored with."""
    return [row for row in criteria_catalog(path) if not row["reference_only"]]


def judge_calls(names: list[str], turns: int = 1, path: str = CONFIG_PATH) -> int:
    """Estimates the judge calls a run will make (turns = turns per case)."""
    catalog = {row["name"]: row for row in criteria_catalog(path)}
    turns = max(1, turns)
    total = 0
    for name in names:
        row = catalog.get(name)
        if not row:
            continue
        if name == "rubric_based_multi_turn_trajectory_quality_v1":
            total += row["samples"] * 2
        elif name == "hallucinations_v1":
            total += 2 * turns  # sentence segmenter + per-sentence verifier
        else:
            total += row["samples"] * turns
    return total



# --------------------------------------------------------------- live sessions


def _session_db_url() -> str:
    path = os.path.abspath(SESSION_DB)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return "sqlite+aiosqlite:///" + path.replace("\\", "/")


def _session_service() -> Any:
    from google.adk.sessions import DatabaseSessionService

    return DatabaseSessionService(db_url=_session_db_url())


async def _list_sessions_async(user_id: str) -> list[dict[str, Any]]:
    service = _session_service()
    response = await service.list_sessions(app_name=APP_NAME, user_id=user_id)
    sessions = getattr(response, "sessions", response) or []
    rows = [
        {
            "id": session.id,
            "updated": float(getattr(session, "last_update_time", 0) or 0),
        }
        for session in sessions
    ]
    rows.sort(key=lambda row: row["updated"], reverse=True)
    return rows


def _first_text(content: Any) -> str:
    """Returns the first visible text of a message, squeezed to one line."""
    for part in (content or {}).get("parts") or []:
        if not isinstance(part, dict):
            continue
        text = part.get("text")
        if text and not part.get("thought"):
            return " ".join(str(text).split())[:90]
    return ""


def session_labels(user_id: str = DEFAULT_USER) -> dict[str, dict[str, Any]]:
    """First user query and turn count per session, from one cheap SQL read."""
    path = os.path.abspath(SESSION_DB)
    if not os.path.exists(path):
        return {}
    labels: dict[str, dict[str, Any]] = {}
    try:
        uri = "file:" + Path(path).as_posix() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error:
        return labels
    try:
        rows = conn.execute(
            "select session_id, event_data from events "
            "where app_name = ? and user_id = ? order by timestamp asc",
            (APP_NAME, user_id),
        )
        for session_id, blob in rows:
            item = labels.setdefault(session_id, {"first_query": "", "turns": 0})
            try:
                event = json.loads(blob)
            except (TypeError, ValueError):
                continue
            if (event.get("author") or "") != "user":
                continue
            item["turns"] += 1
            if not item["first_query"]:
                item["first_query"] = _first_text(event.get("content"))
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return labels


def live_sessions(user_id: str = DEFAULT_USER, limit: int = 25) -> list[dict[str, Any]]:
    """Lists stored chat sessions with a readable first query, newest first."""
    rows = asyncio.run(_list_sessions_async(user_id))[:limit]
    labels = session_labels(user_id)
    for row in rows:
        label = labels.get(row["id"], {})
        row["first_query"] = label.get("first_query") or ""
        row["turns"] = label.get("turns", 0)
    return rows


async def _load_events_async(user_id: str, session_id: str) -> list[Any]:
    service = _session_service()
    session = await service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    return list(session.events) if session else []


def _slug(text: str, limit: int = 48) -> str:
    """Turns a case name into a file-safe id, the way adk web names cases."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return cleaned[:limit].strip("_")


def capture_session(
    user_id: str, session_id: str, name: str = "", note: str = ""
) -> str:
    """Saves one stored session as an online eval case; returns the file path.

    The raw ADK events are stored verbatim - tool calls, tool responses, the
    agent text and its authors - because the rubric judges need all of them.
    """
    events = asyncio.run(_load_events_async(user_id, session_id))
    turns = sum(1 for event in events if (getattr(event, "author", "") or "") == "user")
    if not turns:
        raise ValueError("session has no user turn to evaluate")

    label = session_labels(user_id).get(session_id, {})
    display = (name or label.get("first_query") or session_id).strip() or session_id

    _ensure_dir(CASES_DIR)
    base = _slug(display) or f"case_{session_id}"
    case_id = base
    suffix = 2
    while os.path.exists(os.path.join(CASES_DIR, case_id + ".json")):
        case_id = f"{base}_{suffix}"
        suffix += 1

    payload = {
        "case_id": case_id,
        "name": display,
        "first_query": label.get("first_query", ""),
        "source": "live_capture",
        "app_name": APP_NAME,
        "user_id": user_id,
        "session_id": session_id,
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "turns": turns,
        "config": {
            "model": os.getenv("ADK_MODEL", "deepseek/deepseek-chat"),
            "temperature": os.getenv("ADK_TEMPERATURE", ""),
            "rag_top_k": os.getenv("RAG_TOP_K", ""),
        },
        "events": [event.model_dump(mode="json") for event in events],
    }
    path = os.path.join(CASES_DIR, case_id + ".json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path


def load_case(case_id: str) -> dict[str, Any]:
    """Loads one captured case by id or by file path."""
    path = (
        case_id
        if case_id.endswith(".json")
        else os.path.join(CASES_DIR, case_id + ".json")
    )
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def list_cases() -> list[dict[str, Any]]:
    """Lists captured cases, newest first (without loading the events)."""
    _ensure_dir(CASES_DIR)
    rows = []
    for name in os.listdir(CASES_DIR):
        if not name.endswith(".json"):
            continue
        path = os.path.join(CASES_DIR, name)
        try:
            with open(path, encoding="utf-8") as handle:
                case = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        rows.append(
            {
                "case_id": case.get("case_id", name[: -len(".json")]),
                "name": case.get("name")
                or case.get("first_query")
                or case.get("note")
                or case.get("case_id", name[: -len(".json")]),
                "session_id": case.get("session_id", ""),
                "captured_at": case.get("captured_at", ""),
                "turns": case.get("turns", 0),
                "note": case.get("note", ""),
                "path": path,
            }
        )
    rows.sort(key=lambda row: row["captured_at"], reverse=True)
    return rows


def delete_case(case_id: str) -> None:
    """Deletes one captured case file."""
    path = os.path.join(CASES_DIR, case_id + ".json")
    if os.path.exists(path):
        os.remove(path)


def list_results() -> list[dict[str, Any]]:
    """Lists online eval runs, newest first."""
    _ensure_dir(RESULTS_DIR)
    rows = []
    for name in os.listdir(RESULTS_DIR):
        if not name.endswith(".json"):
            continue
        path = os.path.join(RESULTS_DIR, name)
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        summary = payload.get("summary") or {}
        rows.append(
            {
                "run_id": payload.get("run_id", name[: -len(".json")]),
                "created_at": payload.get("created_at", ""),
                "criteria": payload.get("criteria") or [],
                "names": [
                    case.get("name") or case.get("case_id", "")
                    for case in payload.get("cases") or []
                ],
                "cases": summary.get("cases", len(payload.get("cases") or [])),
                "turns": summary.get("turns", 0),
                "judge_calls": payload.get("judge_calls", 0),
                "path": path,
            }
        )
    rows.sort(key=lambda row: row["created_at"], reverse=True)
    return rows


def load_result(run_id: str) -> dict[str, Any]:
    """Loads one online eval result by run id or file path."""
    path = (
        run_id
        if run_id.endswith(".json")
        else os.path.join(RESULTS_DIR, run_id + ".json")
    )
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
