# Lending Agent

A multi-agent lending-assistant that answers natural-language
questions about a small synthetic loan portfolio — policy compliance, financial
ratios, and company/policy documents — and politely declines anything outside
that scope (predictions, advice, unrelated topics).

Example: *"Is Apex Foods within our lending policy?"* → the agent retrieves C1's
2026Q3 figures, computes debt-to-equity ratio (2.7) and interest coverage (3.0), fetches
the current policy limits (v2: D/E ≤ 2.5, IC ≥ 2.0), and answers "No —
non-compliant", citing the tables and doc ids it used.

## Architecture

At runtime, a request moves through the system like this:

```
Model Serving request
  |
  v
agent.py -- MLflow pyfunc wrapper
  |         lending_agent endpoint (CPU Small, scale-to-zero)
  |         unwraps the chat message and returns {messages, answer, valid}
  |
  v
Coordinator / planner (src/graph.py) <--- databricks-gpt-oss-20b
  |         plans batches and delegates through the agent node;
  |         same LLM also powers the specialists and final compose
  |         up to 8 delegated tasks per question
  |
  |  tasks + prior context go out in parallel (langgraph Send)
  |
  +-- ANALYST: financial figures and ratios
  |     query_financials -> Unity Catalog table: financials
  |       (Spark in notebooks; Serverless SQL warehouse on serving)
  |     calculate_ratio -> local Python; no external service
  |
  +-- RESEARCHER: commentary, news and policy text
  |     search_documents -> AI Search endpoint: lending_ep
  |       -> Delta Sync index: workspace.lending_agent.doc_index
  |       -> source chunks in Unity Catalog: doc_chunks
  |       (fallback: in-memory embeddings via databricks-gte-large-en)
  |
  +-- RISK: policy compliance and sector concentration
        check_policy -> analyst-supplied D/E and interest coverage
                       + Unity Catalog table: loan_exposures
                       + policy limits and sector map from src/config.py

Every specialist returns a structured Message to the coordinator:
  {task_id, sender, task, context, status, result, evidence, error}

If risk is missing a ratio, it returns input_required and the coordinator
asks the analyst for it before checking policy. Failed tasks are retried
once; the coordinator can also delegate again or stop with a limitation.

When no more batches are needed:
  |
  v
Compose (src/graph.py)
  |  synthesizes only the collected evidence; cites tables or [doc_id]s
  |  shows table/document conflicts and reports missing or failed steps
  |
  v
Validate (src/graph.py)
  |  checks answer numbers against tool evidence
  |  one unsupported-draft rewrite, then suppresses unverified figures
  |
  v
Final answer, with its evidence trail
```

* **Coordinator** (`src/graph.py`): an LLM call with a `Plan` schema (structured
  output) decides which tasks to delegate next, in batches. Tasks in one batch run
  in parallel. It re-plans after every batch using the results so far, up to
  `MAX_DELEGATIONS = 8` tasks per question.
* **Specialist agents** (`src/agents.py`): each has a system prompt, a small tool
  set, and a ReAct-style loop (max 5 tool rounds, one retry per task). The `risk`
  agent returns `input_required` until the analyst has already produced
  `debt_to_equity` and `interest_coverage` for that company, which forces the
  natural analyst → risk ordering without hardcoding it.
* **Compose**: synthesizes the final answer from the accumulated messages only,
  citing table names or `[doc_id]`s, and stating clearly what failed or is missing.
* **Validate**: every number in the answer must appear in the tool evidence
  (±0.05, ignoring ids, dates, quarters and versions). One rewrite is allowed;
  after that the agent refuses to report the unverified figures.

Two orchestration modes are supported: `supervisor` (default — replan after every
batch) and `plan_first` (stick to the first plan unless a task fails).

## Repository layout

| Path | Purpose |
| --- | --- |
| `notebooks/00_setup` | Create the UC schema, volume and tables |
| `notebooks/01_generate_data` | Generate synthetic financials, exposures and documents |
| `notebooks/02_build_index` | Chunk documents, build the AI Search (Delta Sync) index |
| `notebooks/03_demo` | Run the agent interactively, with MLflow tracing to UC |
| `notebooks/04_evaluate` | Run the test suite in both modes, log metrics to MLflow |
| `notebooks/05_deploy` | Log, validate, register and smoke-test the serving model |
| `src/config.py` | All settings: endpoints, schema, policies, companies, limits |
| `src/data_gen.py` | Synthetic data generator with planted edge cases |
| `src/tools.py` | Agent tools + Spark/SQL-warehouse table access |
| `src/agents.py` | Specialist agents, message schema, tool runner |
| `src/graph.py` | Coordinator, planner, compose, validator, LangGraph wiring |
| `src/evaluate.py` | Test-suite runner and the nine metrics |
| `eval/test_cases.json` | 15 test cases in 6 categories |
| `agent.py` | MLflow pyfunc wrapper that exposes the graph for Model Serving |
| `requirements.txt` | Pinned dependencies (each notebook installs them itself) |

## Framework choices

* **LangGraph** for orchestration — an explicit state graph with conditional edges
  and `Send` for parallel task fan-out, instead of a single agent loop. Batching,
  delegation budgets and the validate/rewrite cycle are all first-class graph
  structure.
* **langchain-core tools + ChatDatabricks** — tools are plain functions; the LLM
  (`databricks-gpt-oss-20b`, temperature 0, pay-per-token Foundation Model API)
  selects them and fills in their arguments via standard tool calling.
* **Databricks AI Search (Vector Search)** for retrieval — a Delta Sync index over
  `doc_chunks` with managed embeddings (`databricks-gte-large-en`), so new
  documents are indexed automatically. An in-memory cosine-similarity fallback
  exists for environments without the index (`USE_VECTOR_SEARCH = False`).
* **MLflow 3.x file-based pyfunc logging** — the serving model is
  `mlflow.pyfunc.log_model(python_model="agent.py", code_paths=["src"])`: no
  pickling of the LangGraph app, the agent is rebuilt from source at load time,
  and the declared resources (model endpoints, AI Search index, UC tables) are
  granted to the serving endpoint automatically.
* **Databricks SDK statement execution** for table reads on Model Serving, where
  no Spark session exists: `_rows()` tries Spark (notebooks) and falls back to a
  SQL warehouse (`WAREHOUSE_ID`) with proper type casting.
* **MLflow traces in Unity Catalog** for observability (tables prefixed `demo_`
  in `workspace.lending_agent`), and an LLM-judge in the evaluation suite.

## Data and assumptions

* Everything is **synthetic** (`src/data_gen.py`, seed 42): 8 companies across 8
  sectors, quarterly financials 2024Q4–2026Q3, active/closed loan exposures, and
  markdown documents (earnings commentary, news, press releases, two policy
  versions, a concentration rule) chunked one chunk per `##` section (35 chunks).
* **Fixed time**: `ASSESSMENT_DATE = 2026-12-29`, `LATEST_QUARTER = 2026Q3`.
* **Policy rules** (v1 effective 2024-01-01: D/E ≤ 3.0, IC ≥ 1.5; v2 effective
  2026-01-01: D/E ≤ 2.5, IC ≥ 2.0 — current). No single sector may exceed 30% of
  total active loan exposure.
* **Planted edge cases** the evaluation targets: C1 2026Q3 fails v2 but passes v1
  (D/E 2.7, IC 3.0); C2 has a missing 2026Q2 quarter; C3 reports in USD thousands
  while the others report USD millions; C3 has a debt spike in 2026Q3; one
  duplicated financials row; C6 (Energy) exceeds the 30% sector cap; C1's press
  release (revenue 420) conflicts with the official table (400).
* Financial figures are the source of truth; when a document disagrees with a
  table, the answer shows both and favors the table.

## Evaluation

`eval/test_cases.json` holds 15 cases across 6 categories: single-hop,
multi-hop, parallel (multi-company), missing data, conflicts, and decline
(out-of-scope). `notebooks/04_evaluate` runs both modes and logs to MLflow:

* `task_completion` (correct **and** validated), `correctness` (expected numbers
  and phrases), `routing` (right agents), `tool_selection`, `argument_accuracy`,
  `tool_success`, `handoff_success`, `source_recall`, and `groundedness`
  (LLM judge: every claim supported by evidence), plus latency and token usage.

## Deployment

`notebooks/05_deploy` logs the agent (with declared resources and pinned
requirements), validates it **in a fresh environment** (`env_manager="uv"` —
the prediction must succeed before anything is registered), registers it as
`workspace.lending_agent.lending_agent`, and smoke-tests the resulting endpoint.

The `lending_agent` Model Serving endpoint (CPU Small, scale-to-zero) accepts
`{"messages": [{"role": "user", "content": "..."}]}` and returns
`{messages, answer, valid}`. On serving, table reads go through the SQL
warehouse; in notebooks they use Spark directly.

## Limitations

* Demo-grade, synthetic data at toy scale (63 financial rows, 35 chunks) — not
  production use and not financial advice.
* `databricks-gpt-oss-20b` intermittently emits malformed structured-output tool
  calls. The planner retries twice and falls back to an empty plan (straight to
  compose), which degrades routing quality on rare questions instead of failing.
* Tools read **whole tables** per call (`SELECT *`, no filter pushdown); fine at
  this scale, not at real scale.
* The validator checks *numbers* against evidence; prose claims are only checked
  by the evaluation-time LLM judge, not in production answers.
* Retrieval is RAG-based: a policy clause can be missed if the relevant chunk
  does not surface in the search.
* Scale-to-zero on the endpoint means the first request after idle waits for a
  cold start (tens of seconds).
* Two table-access code paths (Spark in notebooks, SQL warehouse on serving) are
  kept behaviorally equivalent but are distinct implementations.
* Single workspace/schema, English only, no multi-tenant or PII handling.
