# Atenxion Bank - local ADK 2 multi-agent agent

A local reproduction of the observable behaviour of the Atenxion **Products Info
Agent** (Knowledge Base / RAG capability), built with Google's
[Agent Development Kit 2.x](https://adk.dev) and **DeepSeek** as the model.

```text
User
  |
  v
intent_router_agent          mode=chat, reasoning_effort=low
  |  (transfer_to_agent)
  v
products_info_agent          mode=chat, reasoning effort: none
  |
  +--> search_bank_knowledge()        "Atenxion Bank Products N Services tool" (local RAG)
  +--> atenxion_bank_fd_calculator()  "Atenxion Bank FD Calculator"           (deterministic)
```

Only **two agents** exist: the Intent Router Agent (root) and the Products Info
Agent. There is no banking API, no transaction execution and no balance lookup.

## Status

| Step | State |
|---|---|
| 1. Environment (`.venv`, `google-adk[eval]==2.9.2`, DeepSeek via LiteLLM) | done, `pip check` clean |
| 2. Tool contracts (`search_bank_knowledge`, `atenxion_bank_fd_calculator`) | done |
| 3. Agents (`intent_router_agent`, `products_info_agent`) | done, offline-verified |
| 4. RAG modules (crawler / ingestion / retriever / embeddings / vector store) | done |
| 5. Local embedding model | verified (`minishlab/potion-base-8M`, 256 dims) |
| 6. Knowledge base | built: 16 pages -> 139 chunks from https://demobank.atenxion.ai/products |
| 7. Live routing test | passed 6/6 prompts, grounded answers with sources |

## Layout

```text
bank_agent/
  __init__.py               package marker (imports .agent for ADK discovery)
  agent.py                  root_agent = intent_router_agent
  model.py                  DeepSeek LiteLlm clients + generation config
  intent_router_agent.py    routing rules, one sub-agent
  products_info_agent.py    product rules, two tools
  fd_calculator.py          deterministic FD math tool
  rag/
    __init__.py
    crawler.py              URLs -> LangChain Documents (source + title kept)
    ingestion.py            chunks -> local embeddings -> persistent Chroma
    retriever.py            read-only top-k retrieval (never rebuilds)
    vector_store.py         persistent index (numpy default, chroma optional)
    embeddings.py           local embedder (model2vec by default)
    rag_tool.py             search_bank_knowledge() ADK tool
scripts/
  check_agents.py           offline agent tree / tool schema check (no API key)
  check_retrieval.py        retrieval-only check against the vector store
  check_embeddings.py       local embedding model check
  check_rag_tool.py         tool-contract smoke test (no API key needed)
```

## Setup

```powershell
python -m venv .venv --without-pip          # Anaconda strips the pip wheel
python -m pip --python .venv install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe freeze > requirements.lock.txt
```

Then put the DeepSeek key in `.env` (copy `.env.example`):

```ini
DEEPSEEK_API_KEY=sk-...
ADK_MODEL=deepseek/deepseek-chat
MAX_OUTPUT_TOKENS=8192
BANK_SOURCE_URLS=https://...
```

## Build the knowledge base

```powershell
# 1. crawl only (verify documents first)
.\.venv\Scripts\python.exe -m bank_agent.rag.crawler --urls https://example.com/fd --out data\raw_documents.json

# 2. chunk + embed + store in persistent Chroma
.\.venv\Scripts\python.exe -m bank_agent.rag.ingestion --from-json data\raw_documents.json --rebuild

# 3. verify retrieval before involving the model
.\.venv\Scripts\python.exe scripts\check_retrieval.py
```

## Run the agents

```powershell
$env:PYTHONUTF8 = "1"                      # LiteLLM on Windows needs UTF-8
.\.venv\Scripts\adk.exe run bank_agent     # terminal chat
.\.venv\Scripts\adk.exe web                # browser UI, pick bank_agent
.\.venv\Scripts\adk.exe eval --help        # built-in evaluation
```

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `DEEPSEEK_API_KEY` | - | DeepSeek API key (required to run the agents) |
| `ADK_MODEL` | `deepseek/deepseek-chat` | LiteLLM model string |
| `MAX_OUTPUT_TOKENS` | `8192` | Output-token cap (`deepseek-chat` max) |
| `CHROMA_DIR` | `./data/chroma` | Persistent vector store location |
| `CHROMA_COLLECTION` | `bank_products` | Chroma collection name |
| `RAG_TOP_K` | `4` | Chunks returned per query |
| `VECTOR_BACKEND` | `chroma_http` | `numpy` | `chroma` (local) | `chroma_http` (Docker) |
| `CHROMA_HOST` | `127.0.0.1` | Chroma server host (chroma_http) |
| `CHROMA_PORT` | `8010` | Chroma server port (chroma_http) |
| `EMBEDDING_BACKEND` | `model2vec` | `model2vec` (numpy) or `fastembed` (ONNX) |
| `EMBEDDING_MODEL` | `minishlab/potion-base-8M` | Local embedding model |
| `BANK_SOURCE_URLS` | - | Comma separated pages the crawler ingests |
| `MAX_CRAWL_PAGES` | `25` | Crawl cap per run |

## Known issues on this machine

* **ONNX Runtime is broken.** `C:/Windows/System32/onnxruntime.dll` (v1.17) is
  picked up instead of the wheel copy and `import onnxruntime` dies with an
  access violation, in every environment. Embeddings therefore use **model2vec**
  (numpy only), which needs no native runtime.
* **Chroma native write path crashes on this machine.** Opening a store works,
  but `collection.add()` dies with an access violation inside its extension
  module, so ingestion hangs and then vanishes. `VECTOR_BACKEND=numpy` is the
  default; use `chroma` only where it works.
* **model2vec / huggingface_hub can stall for minutes on a hub lookup**, so
  `resolve_model_path()` in `rag/embeddings.py` loads the cached snapshot
  directory directly instead of asking the hub.
* **`SSL_CERT_FILE` points at a missing file** (`D:/anaconda/Library/ssl/cacert.pem`),
  which breaks httpx-based downloads. `bank_agent/rag/embeddings.py` repairs it
  to the certifi bundle before downloading a model.
* **`ensurepip` is stripped by Anaconda**, hence `venv --without-pip` above.
* **LiteLLM on Windows** wants `PYTHONUTF8=1`; without it it logs a cost-map
  error and falls back to its local backup.

## Notes and assumptions

* **Model.** Both agents run on DeepSeek through ADK's LiteLLM connector. The
  router uses `reasoning_effort="low"`; the products agent sets no reasoning
  effort. `drop_params=True` prevents provider-unsupported parameters from
  failing a request.
* **Output tokens.** The Atenxion behaviour notes `max output tokens: 128000`.
  `deepseek-chat` accepts at most 8192, so the value is clamped through
  `MAX_OUTPUT_TOKENS` instead of being sent verbatim.
* **Fixed Deposit formula.** Not specified by Atenxion. Default is simple
  interest on a 12-month basis; pass `compounding="monthly"` for monthly
  compounding. The calculator returns only numbers, so the formula is never
  exposed to the user.
* **Router instruction amendment.** The original routing rules name a
  Transaction Execution Agent and a Transaction Query Agent. Those agents are
  not part of this two-agent deployment, so the router instruction adds a clause
  that forbids executing or inventing transactions and returns a safe message.
* **Evaluation.** `google-adk[eval]` is installed (full extra). Deterministic
  criteria such as `tool_trajectory_avg_score` work offline; LLM-as-judge
  criteria (`final_response_match_v2`, `rubric_based_*`, `multi_turn_*`) use a
  Gemini judge model (`judge_model` default `gemini-2.5-flash`) and need a
  Gemini API key.

## Vector store: Chroma in Docker

The default backend is **`chroma_http`** - a Chroma server in Docker. The local
`chromadb` persistent client crashes on this Windows/Anaconda machine (access
violation in its native module), but the server runs fine inside a Linux
container and the Python client only talks HTTP to it.

```powershell
# start (data persists in .\data\chroma-server)
docker compose up -d chroma

# or without compose
docker run -d --name chroma-atenxion -p 8010:8000 `
  -e ANONYMIZED_TELEMETRY=FALSE -e IS_PERSISTENT=TRUE `
  -v D:\eval_Atenxion_Bank\data\chroma-server:/data --restart unless-stopped `
  chromadb/chroma:1.5.9
```

First-time fill of the server (copies the numpy index, no re-embedding):

```powershell
.\.venv\Scripts\python.exe scripts\migrate_numpy_to_chroma.py --rebuild
.\.venv\Scripts\python.exe scripts\check_retrieval.py
```

Rollback to the dependency-free store: set `VECTOR_BACKEND=numpy` in `.env`
(the numpy files in `data\chroma` are untouched).
## Start the demo stack (one command)

```powershell
.\scripts\start_stack.ps1              # Chroma (Docker) + adk web on :8000
.\scripts\start_stack.ps1 -Port 8001   # if 8000 is taken
```

The script starts Docker Desktop if needed, starts (or creates) the
`chroma-atenxion` container, waits for its heartbeat on port 8010, then runs
`adk web` in your terminal so you see the logs.

**Port already in use?** Another `adk web` is still running:

```powershell
Get-NetTCPConnection -LocalPort 8000 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
```

## Streamlit UI (persistent sessions)

An alternative front end to ``adk web`` with the same persistent-session model.

```powershell
docker compose up -d chroma                                        # vector store
.\.venv\Scripts\streamlit.exe run streamlit_app.py                 # http://localhost:8501
```

* Sessions live in SQLite (``data\sessions.db``) through ADK's
  ``DatabaseSessionService``, so history survives restarts and browser
  reloads. Override the file with ``ADK_SESSION_DB`` - e.g. point it at
  ``bank_agent\.adk\session.db`` to share history with ``adk web``.
* The sidebar lists stored sessions (switch / delete), shows the user id, the
  active vector backend and the model.
* Each assistant message has an expandable **internal steps** panel with the
  ``transfer_to_agent`` / ``search_bank_knowledge`` calls and the tool status
  (``ok`` / ``no_results`` / ``not_ready``).
* Session helpers are shared in ``bank_agent/chat_sessions.py`` (usable from
  scripts and tests as well).

Note: ``DatabaseSessionService`` needs SQLAlchemy's **async** engine, which
requires the ``greenlet`` package (in ``requirements.txt``). Without it ADK
fails with a misleading ``create_async_engine is not defined`` error.
## Evaluation dashboard (manual and post-run results)

A second Streamlit app, separate from the chat UI, for reading ADK eval output.

```powershell
# 1. run an evaluation (writes bank_agent\.adk\eval_history\*.evalset_result.json)
.\.venv\Scripts\adk.exe eval bank_agent bank_agent\eval_sets\credit_cards.evalset.json --config_file_path eval_config.json --print_detailed_results

# 2. view the results
.\.venv\Scripts\streamlit.exe run eval_dashboard.py --server.port 8502
#    -> http://localhost:8502
```

* Reads ``bank_agent\.adk\eval_history\*.evalset_result.json`` (override with
  ``ADK_EVAL_HISTORY``); the parser is ``bank_agent\eval_results.py`` and is
  reusable from tests/CLI.
* Per case: a table of **score / threshold / status / gap** for every metric, a
  **Why it failed** block (missing tool calls, ROUGE gap with a precision /
  recall / f1 breakdown, judge verdict), and an **Expected vs actual** panel with
  the tool trajectory and the event trace.
* Informational metrics (the custom efficiency ones) are shown without a
  pass/fail verdict.
* ADK 2.9.2 does not store per-invocation token usage or latency in the result
  file, so those read **n/a**; ADK 2.13 adds the native efficiency criteria
  (``token_usage_v1``, ``invocation_duration_v1``, ``tool_call_count_v1``,
  ``inference_call_count_v1``) which run automatically.

### Choosing which criteria run (cost control)

The **Test set** selector above the criteria picks which file from
``bank_agent/eval_sets/*.evalset.json`` gets evaluated (default
``credit_cards``), or upload one with **Upload an evalset (.json)** - it is
saved to ``bank_agent/eval_sets/<name>.evalset.json`` and appears in the list.
The run is executed against the file currently selected.

``adk eval`` has no ``--criteria`` flag, so the dashboard writes a **filtered
config** per run (``data\eval_runs\config_<timestamp>.json``) and passes it with
``--config_file_path``.

The offline view lists the **seven scoring criteria by plain name, each as a
checkbox** (all ticked by default - untick what you do not need):

| Checkbox | Criteria key | Extra LLM calls per case |
|---|---|---|
| Tool usage - right tools called | ``tool_trajectory_avg_score`` | 0 |
| Response similarity (ROUGE) | ``response_match_score`` | 0 |
| Answer correctness (LLM judge) | ``final_response_match_v2`` | 3 |
| No hallucinations (grounded in sources) | ``hallucinations_v1`` | 2 |
| Answer quality (rubric judge) | ``rubric_based_final_response_quality_v1`` | 1 |
| Tool use quality (rubric judge) | ``rubric_based_tool_use_quality_v1`` | 1 |
| Multi-turn trajectory (rubric judge) | ``rubric_based_multi_turn_trajectory_quality_v1`` | 1 |

The three rubric judges are reference-free (they score what the agent did against
the rubric text in ``eval_config.json``), so they work offline exactly like they
do online - no Vertex AI needed. The multi-turn one needs a case with at least two
turns; ``bank_agent/eval_sets/bank_products.evalset.json`` ships such a case (3
cases: single turn, two turns, single turn) so every criterion has data to score.

Tick the two deterministic ones only for a free smoke run, tick just one judge for
a quality check, or tick all seven for a full run. A caption under the list shows
``n of 7 criteria selected`` plus the resulting judge calls; the run button is
disabled while nothing is ticked.

The informational efficiency metrics (tool / retrieval / agent-hop counts and
response length) are always attached - they are local Python functions and cost
nothing.

Measured here: the two-criteria run took ~20 s with 3 agent LLM calls and **no**
judge calls; the full run ~2-3 min with 8 calls. Logic lives in
``bank_agent\eval_criteria.py`` - ``catalog()``, ``selectable()``,
``custom_names()``, ``judge_calls()``, ``write_run_config()`` (``PRESETS`` is still
there for scripts, it is just no longer used by the UI).

Note: ADK eval CLI imports ``google-cloud-aiplatform`` (~1 GB RAM), so run one
evaluation at a time - and close the UIs while evaluating on a small machine.


### Post-run evaluation (captured sessions)

The **Online** tab scores conversations that actually happened, instead of a
predefined evalset. Four steps, all in the dashboard (port 8502):

1. **Add to the eval set** - the session picker lists stored conversations by
   their **first user query** (with turn count and time), not by session id.
   Keep or edit the suggested *Eval case name* and press **Add Current Session
   To Eval Set**; the raw events - user turns, tool calls, tool responses,
   agent text and authors - are written to ``data/online_eval/cases/<name>.json``
   (a repeated name gets a ``_2`` suffix).
2. **Eval set** - every added case is listed with its own **checkbox**, a *Run
   all* toggle and a per-case delete. Tick the cases you want to score; the
   original conversation in ``data/sessions.db`` is never touched.
3. **Criteria** - tick what to score. Only reference-free criteria can run on a
   live run; the ones that need a golden answer are shown disabled:

   | Criterion | Rubrics | Judge calls |
   |---|---|---|
   | ``rubric_based_final_response_quality_v1`` | 3 (answers the question, grounded in tool output, next step) | 1 per turn |
   | ``rubric_based_tool_use_quality_v1`` | 6 (searched before answering, on-topic query, calculator for numbers, no stray tools, tool actually succeeded, agent surfaced tool failures) | 1 per turn |
   | ``rubric_based_multi_turn_trajectory_quality_v1`` | 3 (reuses details, stays consistent, converges) | 1 per case |
   | ``hallucinations_v1`` | - | 2 per turn |

   ``tool_trajectory_avg_score``, ``response_match_score`` and
   ``final_response_match_v2`` are disabled here: they raise without an
   expected invocation, so they only apply to the manual evalset.
4. **Run + results** - the run is scored per turn *and* per case (same judge
   calls), written to ``data/online_eval/results/online_<ts>.json`` and shown
   with the same look as the offline tab: metric table, per-turn scores, and the
   judge's rubric verdicts with rationales.

How it works: ADK separates *inference* from *scoring*, so the recorded
invocations are handed straight to the metric evaluators
(``DEFAULT_METRIC_EVALUATOR_REGISTRY``) with ``expected_invocations=None`` - the
agent is **not** re-run and only judge calls are paid for. Rubrics live in
``bank_agent/online_eval_config.json`` (see the criteria keys above), one list per
metric. Scoring runs in a subprocess (``python -m bank_agent.online_cli score``)
because ``google.adk.evaluation`` pulls ``google-cloud-aiplatform`` (~1 GB), and
the Streamlit process stays light.

**Known limitation:** the hallucination judge only sees the tool responses of the
 turn it is scoring, so a follow-up turn answered from memory (no fresh tool
 call) scores low even when the earlier turn was grounded. Read that metric per
 turn rather than as a session-wide purity score.

### Dashboard layout

``eval_dashboard.py`` opens on a **canvas landing page** that mirrors the agent
builder: a dotted canvas with this app's topology (Start -> Intent Router ->
Products Info / FD Calculator -> End), a top bar with ``+`` / *Test Agent* /
*Save* / ``⋮`` / **Evaluate**, plus a cosmetic zoom cluster.

**Evaluate** opens a modal whose **left panel** holds the two evaluation views:

| Panel entry | Content |
|---|---|
| **Manual evaluation** | ``adk eval`` runs from ``.adk/eval_history`` plus the *Run new evaluation* block |
| **Post-run evaluation** | captured sessions -> eval set -> criteria -> results |

The panel is a narrow column inside the dialog (Streamlit has no sidebar inside a
modal); the nav is drawn before the content column, so a click swaps the view
without a rerun and the modal stays open. Actions inside the modal (capture,
run) use ``after_action(in_dialog=True)`` in ``eval_pages/common.py`` to re-run
only the dialog fragment.

*Test Agent* opens the chat UI on port 8501. ``+``, *Save* and ``⋮`` are
placeholders - the graph is defined in ``bank_agent/agent.py``.

Code: ``eval_pages/canvas.py`` (landing page + modal), ``common.py`` (shared
helpers), ``offline.py`` and ``online.py`` (the two views).
