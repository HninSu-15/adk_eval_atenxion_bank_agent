"""Persistent chat sessions for the Atenxion Bank agents.

Wraps ADK's ``DatabaseSessionService`` (SQLite) and ``Runner`` so any front end
(Streamlit, a CLI, tests) can create, list, load and continue sessions and the
conversation history survives restarts - the same storage model ``adk web``
uses. Session rows live in ``ADK_SESSION_DB`` (default ``data/sessions.db``).
"""

from __future__ import annotations

import os
import uuid
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import DatabaseSessionService  # noqa: E402
from google.genai import types  # noqa: E402

from bank_agent.agent import root_agent  # noqa: E402
from bank_agent.async_run import run_sync  # noqa: E402

APP_NAME = os.getenv("ADK_WEB_APP_NAME", "bank_agent")
DEFAULT_USER = os.getenv("ADK_USER_ID", "streamlit-user")
SESSION_DB = os.getenv(
    "ADK_SESSION_DB", os.path.join(PROJECT_ROOT, "data", "sessions.db")
)


def session_db_url() -> str:
    """Returns the SQLAlchemy URL of the persistent session database."""
    path = os.path.abspath(SESSION_DB)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return "sqlite+aiosqlite:///" + path.replace("\\", "/")


def new_service() -> DatabaseSessionService:
    """Creates a session service bound to the SQLite store."""
    return DatabaseSessionService(db_url=session_db_url())


async def ensure_session(user_id: str, session_id: str | None = None) -> str:
    """Creates a session and returns its id (or the one provided)."""
    service = new_service()
    target = session_id or ("s-" + uuid.uuid4().hex[:8])
    await service.create_session(
        app_name=APP_NAME, user_id=user_id, session_id=target
    )
    return target


async def list_sessions(user_id: str) -> list[dict[str, Any]]:
    """Lists stored sessions for a user, newest first."""
    service = new_service()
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


async def load_events(user_id: str, session_id: str) -> list[Any]:
    """Loads the stored events of one session."""
    service = new_service()
    session = await service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    return list(session.events) if session else []


async def delete_session(user_id: str, session_id: str) -> None:
    """Deletes a stored session."""
    service = new_service()
    await service.delete_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )


async def run_turn(user_id: str, session_id: str, prompt: str) -> list[Any]:
    """Runs one user turn through the agent and returns the emitted events."""
    service = new_service()
    runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=service)
    message = types.Content(role="user", parts=[types.Part(text=prompt)])
    events: list[Any] = []
    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=message
    ):
        events.append(event)
    return events


def run_async(coroutine: Any) -> Any:
    """Runs a coroutine from a synchronous context (Streamlit, scripts).

    Uses ``async_run.run_sync`` so LiteLLM's queued logging callbacks are
    drained before the event loop closes (no "Task was destroyed" noise).
    """
    return run_sync(coroutine)


def event_text(event: Any) -> str:
    """Returns the visible text of an event (reasoning parts excluded)."""
    parts = getattr(getattr(event, "content", None), "parts", None) or []
    return "".join(
        part.text
        for part in parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    ).strip()


def event_tools(event: Any) -> list[str]:
    """Returns readable tool call / response lines for an event."""
    rows: list[str] = []
    for part in getattr(getattr(event, "content", None), "parts", None) or []:
        call = getattr(part, "function_call", None)
        if call is not None:
            rows.append(f"CALL  {call.name}({dict(call.args or {})})")
        response = getattr(part, "function_response", None)
        if response is not None:
            payload = response.response if isinstance(response.response, dict) else {}
            status = payload.get("status") if isinstance(payload, dict) else None
            count = len(payload.get("results") or []) if isinstance(payload, dict) else 0
            suffix = f" status={status}" if status else ""
            rows.append(f"RET   {response.name}{suffix} results={count}")
    return rows
