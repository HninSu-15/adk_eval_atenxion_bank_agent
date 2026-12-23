"""ADK optimization wiring for the Atenxion Bank agent.

The root agent is the ``intent_router_agent`` (one sub-agent,
``products_info_agent``, no skills). ADK's built-in optimizers rewrite only the
root instruction, so the GEPA root-prompt optimizer (or ADK's
``SimplePromptOptimizer``) is the choice here; the sub-agent prompt is not
rewritten. These modules keep the heavy ADK imports out of the Streamlit
pages: the page imports ``bank_agent.optimize.runner`` only when the user
actually presses Optimize.
"""

from __future__ import annotations

__all__ = ["configs", "runner", "sampler", "usage"]
