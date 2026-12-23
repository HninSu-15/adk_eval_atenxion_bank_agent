Build the local `eval_Atenxion_Bank` ADK agent with the following architecture:

```text
User
  ↓
Intent Router Agent
  ↓
Products Info Agent
  ↓
Local RAG Tool
  ↓
LangChain Retriever
  ↓
Local Chroma
  ↓
Retrieved Banking Information
  ↓
LLM
  ↓
Answer
```

We need TWO ADK agents only:

1. `intent_router_agent`
2. `products_info_agent`

The `products_info_agent` must have access to a local RAG tool.

The local RAG should use:

- LangChain
- Web crawler/web loader
- Text splitting
- Local embedding model initially
- Persistent local Chroma
- Retriever

The RAG should NOT be a separate chatbot. It should be a retrieval tool/capability used by the `products_info_agent`.

Create this structure:

```text
bank_agent/
├── agent.py
├── intent_router_agent.py
├── products_info_agent.py
└── rag/
    ├── __init__.py
    ├── crawler.py
    ├── ingestion.py
    ├── retriever.py
    └── rag_tool.py
```

Responsibilities:

`crawler.py`
- Load configurable web URLs.
- Convert web content into LangChain Documents.
- Preserve source URL/title metadata.

`ingestion.py`
- Split documents into chunks.
- Generate local embeddings.
- Store the embeddings/documents in persistent local Chroma.
- Do not rebuild the database every time the agent starts.

`retriever.py`
- Load the existing local Chroma database.
- Retrieve the most relevant chunks for a user query.
- Preserve source metadata.

`rag_tool.py`
- Expose a simple Python function such as `search_bank_knowledge(query: str)`.
- This function should query the local Chroma retriever and return relevant banking information.
- Make it suitable for registration as an ADK tool.

`products_info_agent.py`
- Create the ADK Products Info Agent.
- Register the RAG search function as a tool.
- Instruct the agent to use the RAG tool for banking product questions.
- Answer only from retrieved knowledge.
- Do not invent unsupported product information, fees, rates, eligibility requirements, or policies.
- If relevant information cannot be found, clearly say that it is unavailable.

`intent_router_agent.py`
- Create the ADK Intent Router Agent.
- Route product-information questions to `products_info_agent`.
- Recognize transaction requests but do not execute transactions.
- Return a safe response for unsupported transaction functionality.
- Handle unrelated questions appropriately.

`agent.py`
- Expose the root ADK agent/application.
- The root agent should use the Intent Router Agent as the entry point.

IMPORTANT DEVELOPMENT ORDER:

1. Create the RAG components.
2. Make the web crawler work.
3. Make document chunking work.
4. Create the local Chroma database.
5. Verify retrieval independently.
6. Expose retrieval through `search_bank_knowledge()`.
7. Connect the RAG tool to `products_info_agent`.
8. Build/connect the Intent Router Agent.
9. Test the complete flow.

Do NOT add transaction APIs, real banking systems, unnecessary agents, cloud vector databases, or a complex frontend.

Keep the model configurable through `.env`.

The main goal is to create a local equivalent of the observable behavior of the Atenxion Products Info Agent's Knowledge Base/RAG capability, not to reproduce Atenxion's internal implementation.