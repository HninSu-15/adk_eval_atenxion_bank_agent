"""Evaluation UI: the agent-graph canvas is the landing page.

The top bar carries **Evaluate**, which opens a modal holding both evaluation
views in a left-hand panel (offline / online).

Run:
    .\\.venv\\Scripts\\streamlit.exe run eval_dashboard.py --server.port 8502
"""
from __future__ import annotations

import os
import sys

import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from eval_pages import canvas as canvas_page  # noqa: E402

LOGO_PATH = os.path.join(PROJECT_ROOT, "assets", "atenxion_logo.png")
PAGE_ICON = LOGO_PATH if os.path.exists(LOGO_PATH) else "\U0001F4CA"

st.set_page_config(
    page_title="Atenxion Bank - Evaluation",
    page_icon=PAGE_ICON,
    layout="wide",
)

canvas_page.render()
