"""Canvas landing page: the agent graph view with the Evaluate modal.

The page mirrors the Atenxion product look: a dotted canvas with the agent
topology and a top bar (``+`` / Test Agent / Save / menu / **Evaluate**).
Evaluate opens a modal holding both evaluation views (manual + post-run).
"""
from __future__ import annotations

import streamlit as st

from eval_pages import offline as offline_page
from eval_pages import online as online_page


CHAT_URL = "http://localhost:8501"

CANVAS_CSS = """
<style>
.ax-wrap {position: relative; height: 560px; border-radius: 16px;
  background-color: #f7f7f8;
  background-image: radial-gradient(#d9d9de 1px, transparent 1px);
  background-size: 22px 22px; border: 1px solid #e7e7ea; overflow: hidden;}
.ax-node {position: absolute; background: #fff; border: 1px solid #e6e6ea;
  border-radius: 12px; box-shadow: 0 1px 2px rgba(16,24,40,.06);
  padding: 10px 12px;}
.ax-node .t {font-size: 13px; font-weight: 600; color: #111;
  margin: 0; line-height: 1.25;}
.ax-node .s {font-size: 11px; color: #8a8a92; margin: 2px 0 0;
  line-height: 1.3;}
.ax-node .pills {margin-top: 8px; display: flex; gap: 6px; flex-wrap: wrap;}
.ax-pill {font-size: 10px; color: #444; background: #f2f2f4;
  border-radius: 999px; padding: 2px 8px;}
.ax-round {position: absolute; background: #fff; border: 1px solid #e6e6ea;
  border-radius: 999px; padding: 10px 18px; font-size: 12px; font-weight: 600;
  color: #111; box-shadow: 0 1px 2px rgba(16,24,40,.06);}
.ax-overview {position: absolute; right: 18px; bottom: 18px; width: 236px;
  height: 152px; background: #fff; border: 1px solid #e6e6ea;
  border-radius: 12px; box-shadow: 0 6px 18px rgba(16,24,40,.10); padding: 10px;}
.ax-ov-title {font-size: 10px; letter-spacing: .09em; color: #8a8a92;
  font-weight: 700;}
div.st-key-ax_evaluate button {
  background: linear-gradient(135deg, #10b981 0%, #22c55e 100%) !important;
  border: 1px solid #0f9d70 !important;
  border-radius: 10px !important;
  min-height: 38px !important;
  padding: 0.28rem 0.85rem !important;
  font-size: 0.9rem !important;
  line-height: 1.2 !important;
  box-shadow: 0 3px 10px rgba(16, 185, 129, .28) !important;
  transition: transform .12s ease, box-shadow .12s ease !important;}
div.st-key-ax_evaluate button:hover {
  background: linear-gradient(135deg, #0ea472 0%, #16a34a 100%) !important;
  border-color: #0b7f5a !important;
  box-shadow: 0 5px 14px rgba(16, 185, 129, .40) !important;
  transform: translateY(-1px) !important;}
div.st-key-ax_evaluate button:active {
  transform: translateY(0) !important;
  box-shadow: 0 4px 12px rgba(16, 185, 129, .35) !important;}
div.st-key-ax_evaluate button p {
  color: #ffffff !important;
  font-weight: 600 !important;
  letter-spacing: .015em;}
div.st-key-ax_evaluate button svg {color: #ffffff !important;}
div.st-key-ax_topbar div[data-testid="stHorizontalBlock"] {
  gap: 0.15rem !important;
  align-items: center;
  justify-content: flex-end !important;}
div.st-key-ax_topbar div[data-testid="stColumn"] {
  padding: 0 !important;
  width: auto !important;
  min-width: 0 !important;
  flex: 0 0 auto !important;}
div.st-key-ax_topbar button {margin: 0 !important;}
div.st-key-ax_topbar button p {white-space: nowrap;}
</style>
"""

CANVAS_HTML = """<div class="ax-wrap">
<svg viewBox="0 0 1200 480" style="width:100%;height:480px;display:block">
<path d="M130 231 H190" stroke="#c9c9d1" fill="none" stroke-width="1.6"/>
<path d="M400 231 H470" stroke="#c9c9d1" fill="none" stroke-width="1.6"/>
<path d="M680 231 C715 231 715 112 750 112" stroke="#c9c9d1" fill="none" stroke-width="1.6"/>
<path d="M680 231 C715 231 715 368 750 368" stroke="#c9c9d1" fill="none" stroke-width="1.6"/>
<path d="M980 112 C1022 112 1022 231 1070 231" stroke="#c9c9d1" fill="none" stroke-width="1.6"/>
<path d="M980 368 C1022 368 1022 231 1070 231" stroke="#c9c9d1" fill="none" stroke-width="1.6"/>
<rect x="40" y="203" width="90" height="56" rx="16" fill="#ffffff" stroke="#d9d9de" stroke-width="1.6"/>
<text x="85" y="239" text-anchor="middle" font-size="14" font-weight="600" fill="#6b6b74">Start</text>
<rect x="190" y="176" width="210" height="112" rx="14" fill="#ffffff" stroke="#d9d9de" stroke-width="1.6"/>
<text x="295" y="224" text-anchor="middle" font-size="15" font-weight="600" fill="#111111">Intent Router</text>
<text x="295" y="246" text-anchor="middle" font-size="12" fill="#8a8a92">routes the question</text>
<rect x="470" y="176" width="210" height="112" rx="14" fill="#ffffff" stroke="#d9d9de" stroke-width="1.6"/>
<text x="575" y="224" text-anchor="middle" font-size="15" font-weight="600" fill="#111111">Products Info</text>
<text x="575" y="246" text-anchor="middle" font-size="12" fill="#8a8a92">RAG + FD calculator</text>
<rect x="750" y="64" width="230" height="96" rx="14" fill="#ffffff" stroke="#d9d9de" stroke-width="1.6"/>
<text x="865" y="110" text-anchor="middle" font-size="14" font-weight="600" fill="#111111">Search bank RAG</text>
<text x="865" y="132" text-anchor="middle" font-size="12" fill="#8a8a92">search_bank_knowledge</text>
<rect x="750" y="320" width="230" height="96" rx="14" fill="#ffffff" stroke="#d9d9de" stroke-width="1.6"/>
<text x="865" y="366" text-anchor="middle" font-size="14" font-weight="600" fill="#111111">FD Calculator</text>
<text x="865" y="388" text-anchor="middle" font-size="12" fill="#8a8a92">atenxion_bank_fd_calculator</text>
<rect x="1070" y="203" width="90" height="56" rx="16" fill="#ffffff" stroke="#d9d9de" stroke-width="1.6"/>
<text x="1115" y="239" text-anchor="middle" font-size="14" font-weight="600" fill="#6b6b74">End</text>
</svg>
</div>
"""

@st.dialog("Evaluate", width="large")
def evaluate_dialog() -> None:
    """Modal with the two evaluation views in a left-hand panel."""
    pages = {
        "offline": ("**Manual evaluation**", offline_page.render),
        "online": ("**Post-run evaluation**", online_page.render),
    }
    current = st.session_state.get("dialog_page", "offline")
    if current not in pages:
        current = "offline"

    nav_col, content_col = st.columns([1, 3.6], gap="medium")
    with nav_col:
        st.caption("EVALUATION")
        for key, (label, _render) in pages.items():
            if st.button(
                label,
                key="dlg_nav_" + key,
                width="stretch",
                type="primary" if key == current else "secondary",
            ):
                # the nav is laid out before the content column, so the new
                # page renders in this same run - no rerun, the modal stays open
                st.session_state.dialog_page = key
    with content_col:
        # Fixed-height box: the dialog keeps one size (no jumping when the view
        # or the result list changes) and its dropdowns live inside the modal -
        # the content scrolls within the box, not with the page behind it.
        body = st.container(height=560, border=False)
        with body:
            pages[current][1](in_dialog=True)


def _top_bar() -> None:
    """Product-style top bar: the action buttons sit close together, right aligned."""
    with st.container(key="ax_topbar"):
        spacer, plus_col, test_col, save_col, menu_col, eval_col = st.columns(
            [6.3, 0.45, 1.2, 0.75, 0.35, 1.1],
            vertical_alignment="center",
            gap="small",
        )
        plus_col.button(
            "+", key="ax_plus", help="Node creation lives in the agent builder, not here.",
            disabled=True,
        )
        test_col.link_button(
            "\U0001F4AC Test Agent", CHAT_URL, help="Opens the chat UI on port 8501"
        )
        save_col.button(
            "\u2713 Save", key="ax_save", disabled=True,
            help="The agent graph is defined in bank_agent/agent.py.",
        )
        menu_col.button("\u22EE", key="ax_menu", disabled=True)
        if eval_col.button("\u25C9 Evaluate", key="ax_evaluate", type="primary"):
            evaluate_dialog()


def _canvas_toolbar() -> None:
    """Bottom-left zoom cluster and the Detail View toggle (visual parity)."""
    zoom, toggle = st.columns([1.1, 2.2], vertical_alignment="center")
    z1, z2, z3, z4 = zoom.columns(4)
    z1.button("\u2212", key="ax_zoom_out", disabled=True)
    z2.button("+", key="ax_zoom_in", disabled=True)
    z3.button("\u26F6", key="ax_zoom_fit", disabled=True)
    z4.button("\U0001F5D1", key="ax_clear", disabled=True)
    toggle.toggle("Detail View", value=True, key="ax_detail", disabled=True)


def render() -> None:
    """Landing page: header, top bar, canvas, toolbar."""
    st.markdown("#### Atenxion Bank \u00b7 agent graph")
    st.caption("bank_agent \u00b7 Start \u2192 intent_router_agent \u2192 products_info_agent \u2192 tools (search_bank_knowledge, atenxion_bank_fd_calculator) \u2192 End")

    _top_bar()
    st.markdown(CANVAS_CSS, unsafe_allow_html=True)
    st.markdown(CANVAS_HTML, unsafe_allow_html=True)
    _canvas_toolbar()
