# AgenticOS — Multi-Agent LLM Operations Assistant

AgenticOS is a multi-agent system that investigates building-operations issues
(HVAC alarms, energy spikes, maintenance questions, etc.) using a
**Planner → Specialist Agents → Supervisor** architecture, built with
[LangGraph](https://github.com/langchain-ai/langgraph) and
[LangChain](https://github.com/langchain-ai/langchain), running on a local,
open-source LLM via [Ollama](https://ollama.com/) — no external API keys or
hosted model costs required.

A user submits a free-text request through a Streamlit UI. A **Planner** agent
decides which specialist agents are relevant, those specialists investigate in
parallel using real tool-calling against a SQLite-backed data layer, and a
**Supervisor** agent synthesizes everything into one final answer — complete
with a reasoning log, per-step timings, and token usage, all shown in the UI.

## Architecture

```
                ┌─────────┐
   request ──▶  │ Planner │  (decides which agents to run)
                └────┬────┘
                     │
        ┌────────────┼─────────────┬───────────────┐
        ▼            ▼             ▼               ▼
   Alarm Agent  Asset Agent  Documentation Agent  Energy Agent
        │            │             │               │
        └────────────┴─────────────┴───────────────┘
                     │
                     ▼
               ┌────────────┐
               │ Supervisor │  (synthesizes final answer)
               └────────────┘
```

- **Planner** — an LLM call bound to a single "fake" tool (`assign_agents`)
  used purely to force a structured decision: which of the four specialists
  should handle this request, and why.
- **Specialist agents** (Alarm, Asset, Documentation, Energy) — each is bound
  to exactly one real tool function and runs a standard tool-calling loop:
  ask the model → the model requests a tool call → the code executes the real
  Python function → the result is fed back to the model → the model
  summarizes. Alarm and Asset agents query a real SQLite database
  (`data/agenticos.db`); Documentation and Energy are currently mocked
  pending a real data source.
- **Supervisor** — takes every specialist's findings and synthesizes one
  coherent final answer (summary, probable causes, recommended next steps).
- **`no_agents` fallback** — if the Planner can't decide on any agents (model
  error, or it declines to call the tool), the graph routes to a dedicated
  fallback node instead of silently dead-ending, so the user always gets an
  explanation rather than an empty answer.

Every LLM call in the graph is wrapped in a `safe_invoke()` helper that
catches connectivity/runtime errors (e.g. Ollama not running) so a single
failed call degrades gracefully instead of crashing the whole app.

## Screenshots

**Single-agent investigation (Alarm Agent) — "Why is AHU-01 showing a high supply air temperature alarm?"**

| Home / request form | Agent execution flow & timings |
|---|---|
| ![Home screen](docs/screenshots/01_home.png) | ![Execution flow](docs/screenshots/02_execution_flow.png) |

| Findings & root cause | Recommended actions |
|---|---|
| ![Findings and root cause](docs/screenshots/03_findings_rootcause.png) | ![Recommended actions](docs/screenshots/04_recommended_actions.png) |

| Priority, confidence & conversation memory |
|---|
| ![Priority and confidence](docs/screenshots/05_priority_confidence.png) |

**Multi-agent investigation (Alarm + Documentation Agents) — "CH-01 is showing an alarm, and I also want to check its documentation and recent energy usage."**

| Multi-agent execution flow | Findings across agents |
|---|---|
| ![Multi-agent run](docs/screenshots/06_multi_agent_run.png) | ![Multi-agent findings](docs/screenshots/07_multi_agent_findings.png) |

| Root cause & recommended actions |
|---|
| ![Multi-agent root cause](docs/screenshots/08_multi_agent_rootcause.png) |

These screenshots show the Streamlit console at `localhost:8501`, with Ollama
connected locally, running two separate investigations end-to-end: the
Planner selecting agents, specialist agents calling their tools against the
SQLite data layer, and the Supervisor synthesizing an Executive Summary,
Findings, Root Cause, Recommended Actions, Priority, and Confidence score —
along with the reasoning log and conversation memory panels.

## Tech Stack

| Layer | Tech |
|---|---|
| Orchestration | LangGraph (`StateGraph`, conditional edges, shared state) |
| LLM integration | LangChain (`bind_tools`, message types) |
| Model | Local LLM via Ollama (default: `qwen2.5:3b-instruct`) |
| Data layer | SQLite (parameterized queries, ABC-based tool interfaces) |
| UI | Streamlit |
| Testing | pytest (21 tests, mocked LLM — no live model needed) |
| CI | GitHub Actions (runs the test suite on every push) |

## Project Structure

```
graph_agent/
├── graph_agent.py          # Core LangGraph app: nodes, tools, graph wiring
├── app_ui.py                # Streamlit front end
├── config.py                 # Environment-based configuration (.env support)
├── data/
│   ├── seed_db.py            # Seeds data/agenticos.db with sample assets & alarms
│   └── agenticos.db          # SQLite database (generated by seed_db.py)
├── tests/
│   └── test_graph_agent.py   # pytest suite (fake LLM, no Ollama required)
├── docs/
│   └── screenshots/            # UI screenshots used in this README
├── experiments/               # Early prototypes, kept for reference only
├── .github/workflows/tests.yml  # CI: runs pytest on every push/PR
├── requirements.txt           # Runtime dependencies (pinned)
├── requirements-dev.txt       # Dev-only dependencies (pytest)
└── .env.example                # Template for local configuration
```

## Setup

### 1. Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com/) installed and running locally

### 2. Install Ollama and pull a model
```bash
ollama pull qwen2.5:3b-instruct
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment (optional)
```bash
cp .env.example .env
# Edit .env if you're using a different model or Ollama host
```

### 5. Seed the database
```bash
python data/seed_db.py
```

### 6. Run the app
```bash
streamlit run app_ui.py
```
Or run the graph directly from the command line:
```bash
python graph_agent.py
```

## Running Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -v
```

The test suite uses a scripted fake LLM (`FakeToolCallingModel`) so it runs
fully offline — no Ollama server required. It covers the SQLite tools, error
handling (`safe_invoke`), each node in the graph, the `no_agents` fallback
path, and two full end-to-end graph runs.

CI (`.github/workflows/tests.yml`) runs this same suite automatically on every
push and pull request, against Python 3.11 and 3.12.

## Design Notes

- **Dependency inversion via ABCs** — each tool (`AlarmTool`, `AssetTool`,
  `DocumentationTool`, `EnergyTool`) is defined as an abstract interface, with
  swappable mock and real (SQLite-backed) implementations behind it. This is
  why Asset/Alarm could move from mocked to real data without changing
  anything in the graph or agent logic.
- **Graceful degradation over hard failures** — every LLM call and every DB
  query is wrapped in error handling that returns a useful partial result
  (e.g. the Supervisor still surfaces raw specialist findings if the final
  synthesis call fails) rather than crashing the request.
- **Dynamic routing** — the specialists that run per request aren't fixed;
  they're decided at runtime by the Planner's own tool-call output via
  LangGraph's `add_conditional_edges`.

## Known Limitations

- Documentation and Energy tools are mocked; no real backing data source
  exists for them yet.
- Single global model instance and synchronous, blocking graph execution —
  fine for local/demo use, would need rework (async, per-session isolation)
  for multi-user production use.
- No retry/backoff on transient model errors — a failed call is reported
  immediately rather than retried.
