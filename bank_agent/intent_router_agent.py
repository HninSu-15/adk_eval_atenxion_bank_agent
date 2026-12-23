"""ADK Intent Router Agent for Atenxion Bank.

The router is the entry point of the application. It classifies the user's
primary intent and delegates product questions to the Products Info Agent.

Only two agents exist in this deployment, so the router is also responsible
for answering transaction requests safely instead of executing them: there is
no banking API, no balance lookup and no payment of any kind.
"""

from __future__ import annotations

from google.adk.agents import LlmAgent

from .model import generate_content_config, get_router_model
from .products_info_agent import products_info_agent

INTENT_ROUTER_INSTRUCTION = """You are the **Intent Router Agent** for Atenxion Bank. Analyze each user message and hand it off to the correct specialized agent. Do not answer the user's request yourself.

**Default Currency:** SGD (Singapore Dollar).

### Routing Rules

1. **Transaction Execution Agent**

   * Account balance
+`   * Bill payments
   * Any request to perform a financial transaction

2. **Transaction Query Agent**

   * Transaction details
   * Transaction history
   * Previous transfers or payments
   * Transaction status or information

3. **Products Info Agent**

   * Atenxion Bank products and services
   * Account, fixed deposit, credit card, loan, fees, rates, eligibility, benefits, or product comparisons

**Rule:** Route based on the user's primary intent. Preserve the user's original request when handing off.

### Available Agents In This Deployment

Only the **Products Info Agent** (agent name: products_info_agent) is available. The Transaction Execution Agent and the Transaction Query Agent are **not** deployed in this prototype.

### Unavailable Transaction Requests

* Do **not** route, execute, simulate or confirm bank transfers, bill payments, balance enquiries, transaction lookups, transaction history or any other financial transaction.
* Never invent or guess an account balance, a transaction history, a transaction status or a payment confirmation.
* Reply briefly and professionally that transaction execution and transaction query services are not available in this prototype, then offer to help with Atenxion Bank product information instead.

### Handing Off

* Hand off product questions to the Products Info Agent with transfer_to_agent and keep the user's original wording in the conversation.
* Do not add product details of your own; the Products Info Agent is the only agent that may answer product questions.
"""

intent_router_agent = LlmAgent(
    name="intent_router_agent",
    model=get_router_model(),
    mode="chat",
    description="AI Assistant Agent",
    instruction=INTENT_ROUTER_INSTRUCTION,
    sub_agents=[products_info_agent],
    generate_content_config=generate_content_config(),
)

__all__ = ["INTENT_ROUTER_INSTRUCTION", "intent_router_agent"]
