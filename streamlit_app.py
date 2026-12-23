"""Streamlit chat UI for the Atenxion Bank ADK agents.

Sessions are persistent - SQLite through ADK's ``DatabaseSessionService``,
exactly like ``adk web`` - so history survives restarts and browser reloads.
Model, prompts and vector backend all come from ``.env``; this UI only drives
the same ``root_agent`` the CLI and adk web use.

Run:
    .\.venv\Scripts\streamlit.exe run streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from typing import Any

import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bank_agent.chat_sessions import (  # noqa: E402
    DEFAULT_USER,
    SESSION_DB,
    delete_session,
    ensure_session,
    event_text,
    event_tools,
    list_sessions,
    load_events,
    run_async,
    run_turn,
)
from bank_agent.online_cases import session_labels  # noqa: E402
from bank_agent.rag.vector_store import (  # noqa: E402
    chroma_host,
    chroma_port,
    vector_backend,
)


def format_time(timestamp: float) -> str:
    """Formats a session timestamp for the sidebar."""
    if not timestamp:
        return "unknown"
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M")


LOGO_PATH = os.path.join(PROJECT_ROOT, "assets", "atenxion_logo.png")
LOGO_PRESENT = os.path.exists(LOGO_PATH)
LOCKUP_PATH = os.path.join(PROJECT_ROOT, "assets", "atenxion_lockup.png")
LOCKUP_PRESENT = os.path.exists(LOCKUP_PATH)
# Falls back to the building emoji when the artwork file is missing.
LOGO_ICON = LOGO_PATH if LOGO_PRESENT else "\U0001F3E6"

st.set_page_config(page_title="Atenxion Bank Agent", page_icon=LOGO_ICON, layout="centered")

with st.sidebar:
    if LOCKUP_PRESENT:
        st.image(LOCKUP_PATH, width=260)
    else:
        logo_col, title_col = st.columns([1, 5], vertical_alignment="center")
        if LOGO_PRESENT:
            logo_col.image(LOGO_PATH, width=46)
        title_col.title("Atenxion Bank")
    st.caption("Intent Router \u2192 Products Info Agent (RAG)")

    user_id = st.text_input("User id", value=DEFAULT_USER)
    sessions = run_async(list_sessions(user_id))

    session_names = session_labels(user_id)

    def session_label(row: dict) -> str:
        """Shows the first user query instead of the session id."""
        info = session_names.get(row["id"], {})
        name = (info.get("first_query") or "").strip() or row["id"]
        turns = int(info.get("turns", 0) or 0)
        return (
            name[:42]
            + "  \u00b7  "
            + str(turns)
            + (" turn  \u00b7  " if turns == 1 else " turns  \u00b7  ")
            + format_time(row["updated"])
        )

    options = ["new"] + [row["id"] for row in sessions]
    labels = {row["id"]: session_label(row) for row in sessions}
    current = st.session_state.get("session_id")
    index = options.index(current) if current in options else 0

    choice = st.selectbox(
        "Session",
        options,
        index=index,
        format_func=lambda value: "\u2795 new chat" if value == "new" else labels[value],
    )
    if choice == "new":
        st.session_state.pop("session_id", None)
    else:
        st.session_state.session_id = choice

    st.divider()
    if vector_backend() == "chroma_http":
        st.caption(f"Vector store: Chroma (Docker) \u2192 {chroma_host()}:{chroma_port()}")
    else:
        st.caption(f"Vector store: {vector_backend()}")
    st.caption("Sessions DB: " + os.path.basename(SESSION_DB))
    st.caption("Model: " + os.getenv("ADK_MODEL", "deepseek/deepseek-chat"))

    session_id = st.session_state.get("session_id")
    if session_id and st.button("Delete this session", width="stretch"):
        run_async(delete_session(user_id, session_id))
        st.session_state.pop("session_id", None)
        st.rerun()

# ---------------------------------------------------------------- rendering


def render_events(events: list[Any]) -> None:
    """Renders stored or live events as chat bubbles plus a tool trace."""
    pending: list[str] = []
    for event in events:
        author = getattr(event, "author", "") or ""
        tools = event_tools(event)
        if tools:
            pending.extend(tools)
        text = event_text(event)
        if not text:
            continue
        if author == "user":
            with st.chat_message("user"):
                st.markdown(text)
            continue
        with st.chat_message("assistant", avatar=LOGO_ICON):
            if pending:
                with st.expander(f"\U0001F527 internal steps ({len(pending)})"):
                    for row in pending:
                        st.code(row, language="text")
                pending = []
            st.markdown(text)
            st.caption("agent: " + author)
    if pending:
        with st.expander(f"\U0001F527 internal steps ({len(pending)})"):
            for row in pending:
                st.code(row, language="text")


# --------------------------------------------------------------------- chat

st.title("Ask about Atenxion Bank products")
st.caption(
    "Try: **What fixed deposits do you offer?** \u00b7 "
    "**Maturity value for SGD 10,000 at 2.35% for 12 months?** \u00b7 "
    "**Transfer SGD 500 to my friend.**"
)

session_id = st.session_state.get("session_id")

if session_id:
    history = run_async(load_events(user_id, session_id))
    if history:
        render_events(history)
    else:
        st.info("New session - ask your first question below.")
else:
    st.info("Start a new chat, or pick a stored session in the sidebar.")

prompt = st.chat_input("Send a message")
if prompt:
    if not session_id:
        session_id = run_async(ensure_session(user_id))
        st.session_state.session_id = session_id
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.spinner("Thinking..."):
        try:
            run_async(run_turn(user_id, session_id, prompt))
        except Exception as exc:  # noqa: BLE001 - surface it in the UI
            st.error(f"Agent error: {exc}")
    st.rerun()