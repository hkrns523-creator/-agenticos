# Experiments

Early prototypes and benchmarking scripts, kept for reference — not part of the
main application. See `../graph_agent.py` and `../app_ui.py` for the current,
maintained implementation.

- `planner_agent.py` — early flat-script prototype of the planner → specialist
  → supervisor flow, before it was rebuilt as a LangGraph state machine.
- `test_agent.py` — minimal test of a single tool-calling round trip.
- `test_groq.py` — latency benchmark comparing Groq-hosted models
  (Llama 3.3 70B, GPT-OSS-20B) against the local Ollama setup used in
  production. Requires a `GROQ_API_KEY` environment variable.
