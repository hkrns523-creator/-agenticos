# AgenticOS

This is a small multi-agent system I built to explore how agent orchestration
works in practice — a Planner agent figures out which specialist agents are
needed for a request, the specialists go do their thing, and a Supervisor
agent pulls everything together into one final answer.

The example use case is operations/facility management — think "why is this
HVAC unit throwing an alarm, and what should I do about it" — but the
underlying pattern (Planner → Specialists → Supervisor) isn't tied to that
domain specifically.

## Why I built it this way

I wanted to actually understand how tool-calling and multi-agent
orchestration work under the hood, not just use a framework as a black box.
So this started as a single script that made one LLM call with one tool, and
grew step by step into a proper LangGraph pipeline with logging and a UI.
The `test_agent.py` and `planner_agent.py` files are basically that learning
process left in — I kept them instead of deleting them because they show the
progression, and honestly they're useful for explaining the "why" behind the
final design.

## What it actually does

1. You type a request into the UI (or the terminal script).
2. A **Planner agent** looks at the request and decides which specialist
   agent(s) should handle it — it's not hardcoded, the model itself makes
   this call based on what's in the request.
3. Whichever specialists were picked run independently:
   - **Alarm Agent** — checks alarm history for an asset
   - **Asset Agent** — pulls up basic info about the equipment
   - **Documentation Agent** — looks up relevant SOPs/troubleshooting steps
4. A **Supervisor agent** takes whatever the specialists found and writes up
   one clear answer — summary, likely causes, next steps.
5. Every step along the way gets logged, so you can see exactly what the
   Planner decided, what tool got called with what arguments, and what came
   back — not just the final answer.

Note: the "tools" the specialists use are simulated — they return realistic
fake data instead of hitting a real database or API. That was a deliberate
choice for this POC so I could focus on getting the orchestration and
reasoning right first. Swapping them for real API calls later wouldn't
require changing much, since the LLM only ever sees the tool's name,
description, and arguments — not what's inside it.

## Stack

- **Ollama**, running `qwen2.5:3b-instruct` locally — this is the main model
- **Groq** (`llama-3.3-70b-versatile`) — used only for comparison, see the
  evaluation report
- **LangGraph** for the actual orchestration (nodes + conditional routing)
- **LangChain** as the interface to both models
- **Streamlit** for the UI, mainly because it let me focus time on the agent
  logic instead of frontend code

## Files

- `test_agent.py` — the very first thing I got working: one agent, one tool,
  proving the tool-calling loop actually works
- `planner_agent.py` — Planner + all 3 specialists + Supervisor, wired up
  manually with plain Python (no LangGraph yet) — this is where the core
  logic was worked out before I moved it into a graph
- `graph_agent.py` — the real version, same logic but built as a LangGraph
  `StateGraph` with proper dynamic routing and logging
- `test_groq.py` — same tool-calling test run against Groq instead of the
  local model, used for the evaluation report
- `app_ui.py` — the Streamlit UI that wraps `graph_agent.py`

## Running it yourself

You'll need Python 3.10+ and Ollama installed.

```bash
git clone <your-repo-url>
cd agenticos
python -m venv venv
```

Activate it:
```bash
# Windows
.\venv\Scripts\Activate.ps1

# Mac/Linux
source venv/bin/activate
```

Install what's needed:
```bash
pip install langchain-ollama langgraph fastapi uvicorn streamlit langchain-groq
```

Pull the model (this is a few GB, give it a minute):
```bash
ollama pull qwen2.5:3b-instruct
```

If you also want to try the Groq comparison, grab a free API key from
console.groq.com and set it as an environment variable:
```bash
export GROQ_API_KEY="your-key-here"     # Mac/Linux
[System.Environment]::SetEnvironmentVariable('GROQ_API_KEY', 'your-key-here', 'User')   # Windows
```

Then just run the UI:
```bash
streamlit run app_ui.py
```

It'll open in your browser. Type a request like *"Investigate why AHU-01 is
showing a high supply air temperature alarm and suggest next steps"* and hit
Run Investigation. It takes a bit to respond since it's running entirely on
local CPU inference — more on that below.

If you'd rather just see it run in the terminal without the UI:
```bash
python graph_agent.py
```

## Things I noticed while building this (worth knowing before you run it)

- **It's slow.** Each request makes 3-4 separate calls to the local model
  (Planner decision, specialist tool call, specialist answer, Supervisor
  synthesis), and each one takes real time on CPU. Expect anywhere from
  30 seconds to a couple of minutes per request. This is a real tradeoff of
  local, private inference vs. cloud speed — see the evaluation report for
  actual measured numbers against Groq (0.88 seconds for the same kind of
  call).

- **The small model isn't always reliable at tool-calling.** Early on, the
  same question would sometimes trigger a tool call and sometimes not.
  Switching from vague, open-ended prompts to explicit "use this tool to do
  X" instructions fixed most of that — but it's a real limitation of running
  a small model, not a bug in the code.

- **The Planner tends to play it safe.** Given a request like "investigate
  the alarm and suggest next steps," it usually only picks the Alarm Agent,
  even though the Documentation Agent (which has the actual troubleshooting
  steps) would arguably help too. It latches onto the most obvious keyword
  match rather than reasoning through everything the request implies. Also a
  model-size thing, not something wrong with the routing logic itself.

## What I'd do differently with more time

- Run specialist agents in parallel instead of one after another — right now
  they're sequential even though they don't depend on each other, which is
  wasted time
- Try a mid-sized model (7B-14B) to see where the tool-calling reliability
  actually starts to break down
- Add retry logic for when the Planner fails to pick any agent at all
- Replace the simulated tools with real API calls once there's an actual
  backend to hit

More detail on the architecture and the model comparison is in
`AgenticOS_Architecture_Document.docx` and
`AgenticOS_LLM_Evaluation_Report.docx`.
