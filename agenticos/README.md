# AgenticOS — Multi-Agent Operations Intelligence Platform

A local-first, multi-agent LLM system that investigates building/industrial
equipment issues (HVAC alarms, energy anomalies, maintenance history) and
produces a structured investigation report — built with **LangGraph**,
**LangChain**, a local **Ollama** model, and a **Streamlit** UI.

## Architecture

```
                ┌─────────┐
   request ───► │ Planner │ ── decides which specialist agents are relevant
                └────┬────┘
                     │
        ┌────────────┼────────────┬───────────────┐
        ▼            ▼             ▼               ▼
   Alarm Agent  Asset Agent  Documentation Agent  Energy Agent
        │            │             │               │
        └────────────┴──────┬──────┴───────────────┘
                             ▼
                      ┌────────────┐
                      │ Supervisor │ ── synthesizes findings into a report
                      └────────────┘
```

- **Planner** — an LLM call that reads the request (plus recent conversation
  history) and picks which of the four specialist agents should run, via a
  tool call (`assign_agents`). Agent names are validated against a known set
  before routing, so a hallucinated name can't crash the graph.
- **Specialist agents** (alarm / asset / documentation / energy) — each is a
  tool-calling LLM loop bound to exactly one tool. The tool reads real data
  from a local SQLite database (`data/agenticos.db`).
- **Supervisor** — synthesizes all specialist outputs into a structured
  Markdown report (Executive Summary, Findings, Root Cause, Recommended
  Actions, Priority, Confidence).
- **Memory** — a small rolling window (last 5 exchanges) so follow-up
  questions have context.
- Every node is wrapped so that if the local model is unreachable, the graph
  degrades gracefully to an explanatory message instead of crashing
  (see `safe_invoke` and the `no_agents` fallback node).

## Project layout

```
graph_agent.py      # LangGraph state machine: planner, specialists, supervisor
app_ui.py            # Streamlit front end
config.py            # env-driven config (model name, Ollama URL)
memory.py            # rolling conversation memory
logging_config.py    # file logger (logs/agent.log)
data/
  agenticos.db        # seeded SQLite DB (assets, alarms, documentation, energy)
  seed_db.py           # (re)creates and seeds the DB — run this first
experiments/          # early prototypes, kept for reference only (see its README)
```

## Setup

```bash
pip install -r requirements.txt

# Pull the local model (requires Ollama installed: https://ollama.com)
ollama pull qwen2.5:3b-instruct

# Seed the database (creates data/agenticos.db)
python data/seed_db.py

# Run the CLI demo
python graph_agent.py

# Or run the UI
streamlit run app_ui.py
```

Copy `.env.example` to `.env` if you want to override the model or Ollama URL.

## Example request

> "Investigate why AHU-01 is showing a high supply air temperature alarm and suggest next steps."

The planner will typically select `alarm_agent`, `asset_agent`, and
`documentation_agent`; each queries the seeded SQLite data (alarm history,
asset metadata, and the relevant SOP), and the supervisor combines them into
a report with a root cause, recommended actions, and a priority/confidence
rating.

## Running the tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

The test suite mocks the LLM (so it runs fast and needs no Ollama server) but
exercises everything else for real: SQLite lookups, LangGraph routing,
parallel specialist execution, planner-output validation, and memory. It
includes a regression test for a real concurrency bug found during
development — `agent_results`/`timings`/`token_usage` need proper LangGraph
reducers (`Annotated[..., merge_dicts]` / `sum_token_usage`) or the graph
raises `InvalidUpdateError` the moment more than one specialist runs in
parallel.



- Conversation memory and the model client are process-level globals — fine
  for a single-user local demo, not for concurrent multi-user deployment.
- The local 3B model is small; larger Ollama models (or a hosted model) will
  give more reliable tool-call selection at the cost of speed/cost.
- Documentation and energy data are seeded for a handful of example topics —
  see `data/seed_db.py` to extend coverage.
