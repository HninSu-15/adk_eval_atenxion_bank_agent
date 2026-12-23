"""Root ADK agent for the Atenxion Bank application.

``adk run bank_agent`` and ``adk web`` discover ``root_agent`` in this module.
The Intent Router Agent is the entry point; the Products Info Agent is its
only sub-agent.
"""

from __future__ import annotations

from .intent_router_agent import intent_router_agent

root_agent = intent_router_agent

__all__ = ["root_agent"]
