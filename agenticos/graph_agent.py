from typing import TypedDict, Annotated
import operator
import time
import sqlite3
import os
from contextlib import contextmanager
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import StateGraph, END
from abc import ABC, abstractmethod
from config import OLLAMA_MODEL, OLLAMA_BASE_URL
from memory import ConversationMemory
from logging_config import logger

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "agenticos.db")

VALID_AGENTS = {"alarm_agent", "asset_agent", "documentation_agent", "energy_agent"}


def merge_dicts(a: dict, b: dict) -> dict:
    """Reducer for dict-valued state fields (agent_results, timings) that are
    keyed per-agent, so parallel specialist branches can each contribute their
    own key in the same graph step without clobbering each other."""
    return {**a, **b}


def sum_token_usage(a: dict, b: dict) -> dict:
    """Reducer for token_usage: a running total, so parallel branches'
    contributions get added together instead of one overwriting another."""
    return {
        "input_tokens": a.get("input_tokens", 0) + b.get("input_tokens", 0),
        "output_tokens": a.get("output_tokens", 0) + b.get("output_tokens", 0),
        "total_tokens": a.get("total_tokens", 0) + b.get("total_tokens", 0),
    }


@contextmanager
def get_db():
    """Opens a SQLite connection with row access by column name, and
    guarantees it's closed even if the query raises."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


# --- Abstract interfaces ---

class AlarmTool(ABC):
    @abstractmethod
    def get_alarm_history(self, asset_id: str) -> dict:
        pass


class AssetTool(ABC):
    @abstractmethod
    def get_asset_details(self, asset_id: str) -> dict:
        pass


class DocumentationTool(ABC):
    @abstractmethod
    def get_sop(self, topic: str) -> dict:
        pass


class EnergyTool(ABC):
    @abstractmethod
    def get_energy_data(self, asset_id: str) -> dict:
        pass


# --- SQLite-backed implementations (Documentation and Energy tools) ---


class SQLiteDocumentationTool(DocumentationTool):
    def get_sop(self, topic: str) -> dict:
        try:
            with get_db() as conn:
                row = conn.execute(
                    """
                    SELECT topic,
                           sop_title,
                           steps
                    FROM documentation
                    WHERE topic LIKE ?
                    LIMIT 1
                    """,
                    (f"%{topic}%",),
                ).fetchone()

        except sqlite3.Error as e:
            return {
                "topic": topic,
                "error": str(e)
            }

        if row is None:
            return {
                "topic": topic,
                "error": "No SOP found."
            }

        return {
            "topic": row["topic"],
            "sop_title": row["sop_title"],
            "steps": [step.strip() for step in row["steps"].split("\n") if step.strip()]
        }


class SQLiteEnergyTool(EnergyTool):
    def get_energy_data(self, asset_id: str):
        try:
            with get_db() as conn:
                row = conn.execute(
                    """
                    SELECT *
                    FROM energy
                    WHERE asset_id=?
                    ORDER BY recorded_at DESC
                    LIMIT 1
                    """,
                    (asset_id,),
                ).fetchone()

        except sqlite3.Error as e:
            return {
                "asset_id": asset_id,
                "error": str(e)
            }

        if row is None:
            return {
                "asset_id": asset_id,
                "error": "No energy data found."
            }

        return dict(row)


# --- SQLite-backed implementations (real data layer) ---

class SQLiteAssetTool(AssetTool):
    """Reads asset metadata from the local SQLite database (data/agenticos.db)."""

    def get_asset_details(self, asset_id: str) -> dict:
        try:
            with get_db() as conn:
                row = conn.execute(
                    "SELECT asset_id, type, install_date, last_maintenance, location "
                    "FROM assets WHERE asset_id = ?",
                    (asset_id,),
                ).fetchone()
        except sqlite3.Error as e:
            return {"asset_id": asset_id, "error": f"Database error while looking up asset: {e}"}

        if row is None:
            return {"asset_id": asset_id, "error": f"No asset found with ID '{asset_id}'."}

        return dict(row)


class SQLiteAlarmTool(AlarmTool):
    """Reads recent alarm history from the local SQLite database (data/agenticos.db)."""

    def get_alarm_history(self, asset_id: str, limit: int = 5) -> dict:
        try:
            with get_db() as conn:
                rows = conn.execute(
                    "SELECT alarm_type AS type, severity, triggered_at "
                    "FROM alarms WHERE asset_id = ? "
                    "ORDER BY triggered_at DESC LIMIT ?",
                    (asset_id, limit),
                ).fetchall()
        except sqlite3.Error as e:
            return {"asset_id": asset_id, "error": f"Database error while looking up alarms: {e}"}

        return {"asset_id": asset_id, "alarms": [dict(row) for row in rows]}


# --- Active tool instances ---
alarm_tool = SQLiteAlarmTool()
asset_tool = SQLiteAssetTool()
documentation_tool = SQLiteDocumentationTool()
energy_tool = SQLiteEnergyTool()


# --- Plain functions the LLM sees (bridge to the abstraction) ---

def get_alarm_history(asset_id: str) -> dict:
    """Get recent alarm history for a given asset ID."""
    return alarm_tool.get_alarm_history(asset_id)


def get_asset_details(asset_id: str) -> dict:
    """Get details about a physical asset given its ID."""
    return asset_tool.get_asset_details(asset_id)


def get_sop(topic: str) -> dict:
    """Get a standard operating procedure (SOP) relevant to a given topic."""
    return documentation_tool.get_sop(topic)


def get_energy_data(asset_id: str) -> dict:
    """Get energy consumption data for a given asset ID."""
    return energy_tool.get_energy_data(asset_id)


model = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)
memory = ConversationMemory()


class AgentState(TypedDict):
    request: str
    chosen_agents: list[str]
    agent_results: Annotated[dict, merge_dicts]
    final_answer: str
    logs: Annotated[list[str], operator.add]
    timings: Annotated[dict, merge_dicts]
    token_usage: Annotated[dict, sum_token_usage]


def extract_tokens(response) -> dict:
    """Safely reads token usage from a model response, if the provider supports it."""
    usage = getattr(response, "usage_metadata", None)
    if usage:
        return {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        }
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def add_token_usage(existing: dict, new: dict) -> dict:
    """Adds a new usage reading into the running totals dict."""
    return {
        "input_tokens": existing.get("input_tokens", 0) + new["input_tokens"],
        "output_tokens": existing.get("output_tokens", 0) + new["output_tokens"],
        "total_tokens": existing.get("total_tokens", 0) + new["total_tokens"],
    }


def safe_invoke(bound_model, messages):
    """Calls bound_model.invoke and catches connectivity/runtime errors
    (e.g. Ollama not running, timeouts) so a single node failure doesn't
    crash the whole graph. Returns (response, error_message)."""
    try:
        return bound_model.invoke(messages), None
    except Exception as e:
        return None, str(e)


def run_tool_agent_with_log(request: str, tool_func, agent_label: str) -> tuple:
    """Runs the tool-calling loop for a tool function, and logs each step.
    Returns (answer, new_log_entries, elapsed_seconds, token_usage).
    Only returns THIS call's own new log entries (not any prior state), so it's
    safe to run several of these in parallel specialist branches at once."""
    start = time.time()
    tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    logs = []

    agent_model = model.bind_tools([tool_func])
    messages = [HumanMessage(f"Use the {tool_func.__name__} tool to investigate this: {request}")]

    ai_response, err = safe_invoke(agent_model, messages)
    if err:
        logs = logs + [f"[{agent_label}] Error calling model: {err}"]
        logger.error(f"{agent_label} Error: {err}")
        elapsed = round(time.time() - start, 2)
        return (
            f"{agent_label} could not complete its investigation because the model was unreachable.",
            logs, elapsed, tokens,
        )

    tokens = add_token_usage(tokens, extract_tokens(ai_response))
    messages.append(ai_response)

    if ai_response.tool_calls:
        tool_call = ai_response.tool_calls[0]
        logs = logs + [f"[{agent_label}] Calling tool '{tool_call['name']}' with args {tool_call['args']}"]
        logger.info(f"{agent_label} called {tool_call['name']} with args {tool_call['args']}")
        result = tool_func(**tool_call["args"])
        logger.info(f"{agent_label} completed successfully")
        logs = logs + [f"[{agent_label}] Tool result: {result}"]
        messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

        final_response, err = safe_invoke(agent_model, messages)
        if err:
            logs = logs + [f"[{agent_label}] Error calling model: {err}"]
            logger.error(f"{agent_label} Error: {err}")
            elapsed = round(time.time() - start, 2)
            return (
                f"{agent_label} retrieved data but could not summarize it because the model was unreachable.",
                logs, elapsed, tokens,
            )

        tokens = add_token_usage(tokens, extract_tokens(final_response))
        answer = final_response.content
    else:
        answer = f"{agent_label} could not retrieve data this time."
        logs = logs + [f"[{agent_label}] Did not call a tool."]

    elapsed = round(time.time() - start, 2)
    return answer, logs, elapsed, tokens


# Deliberately small and literal: this is a fast-path for obvious small talk,
# not a general intent classifier. Anything ambiguous still goes to the LLM
# planner, which now also has explicit instructions to return no agents for
# non-investigation requests (see planner_node's prompt).
SMALL_TALK_PHRASES = {
    "hi", "hello", "hey", "yo",
    "hi there", "hello there",
    "how are you", "how are you?", "how's it going", "how's it going?",
    "hello, how are you", "hello, how are you?",
    "hi, how are you", "hi, how are you?",
    "thanks", "thank you", "thanks!", "thank you!",
    "what can you do", "what can you do?",
    "who are you", "who are you?",
}


def is_small_talk(request: str) -> bool:
    """Fast, deterministic check for obvious greetings/chit-chat, so these
    never depend on the (small, occasionally unreliable) local LLM correctly
    following the 'return no agents' instruction."""
    return request.strip().lower().rstrip(".!") in SMALL_TALK_PHRASES


def planner_node(state: AgentState) -> dict:
    """Decides which specialist agents should handle the request."""
    start = time.time()

    if is_small_talk(state["request"]):
        elapsed = round(time.time() - start, 2)
        return {
            "chosen_agents": [],
            "logs": ["[Planner] Detected greeting/small talk -- skipping investigation."],
            "timings": {"planner": elapsed},
            "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }

    def assign_agents(agent_names: list[str], reason: str) -> dict:
        """Decide which specialist agents should handle this request.
        agent_names must be chosen from: 'asset_agent', 'alarm_agent', 'documentation_agent', 'energy_agent'.
        Return an EMPTY list if the request is not an equipment/operations
        investigation (e.g. greetings, small talk, unrelated questions).
        """
        return {"agents": agent_names, "reason": reason}

    planner = model.bind_tools([assign_agents])
    conversation = memory.get_context()
    messages = [
        HumanMessage(
            f"""
    You are an industrial investigation planner.

    You must decide which specialist agents are required.

    Available agents:

    - alarm_agent
    - asset_agent
    - documentation_agent
    - energy_agent

    If the user asks a follow-up question about an ONGOING investigation,
    use the previous conversation to understand the context.

    However, if the current request is a greeting, small talk, or otherwise
    NOT a request to investigate equipment/operations (e.g. "Hello, how are
    you?", "thanks!", "what can you do?"), call assign_agents with an EMPTY
    agent_names list and a reason explaining that no investigation was
    requested. Do NOT treat unrelated chat as a continuation of a previous
    investigation just because a previous investigation exists in the
    conversation history.

    Example: if the current request is "Hello, how are you?", the correct
    call is assign_agents(agent_names=[], reason="This is a greeting, not an
    investigation request.") -- even if earlier turns discussed real assets.

    Previous Conversation

    {conversation}

    Current Request

    {state['request']}

    Always call the assign_agents tool.
    """
        )
    ]

    logs = []
    logger.info(f"New Investigation: {state['request']}")
    response, err = safe_invoke(planner, messages)

    if err:
        chosen = []
        tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        logs = logs + [f"[Planner] Error calling model: {err}"]
        logger.error(f"Planner Error: {err}")
    else:
        tokens = extract_tokens(response)
        if response.tool_calls:
            raw_chosen = response.tool_calls[0]["args"]["agent_names"]
            reason = response.tool_calls[0]["args"]["reason"]

            chosen = [a for a in raw_chosen if a in VALID_AGENTS]
            invalid = [a for a in raw_chosen if a not in VALID_AGENTS]

            logs = logs + [f"[Planner] Decided to run: {chosen}. Reason: {reason}"]
            logger.info(f"Planner selected {chosen}. Reason: {reason}")

            if invalid:
                logs = logs + [f"[Planner] Ignored unknown agent name(s) from model: {invalid}"]
                logger.warning(f"Planner hallucinated unknown agent name(s): {invalid}")
        else:
            chosen = []
            logs = logs + ["[Planner] Could not decide on agents this time."]

    elapsed = round(time.time() - start, 2)
    return {
        "chosen_agents": chosen,
        "logs": logs,
        "timings": {"planner": elapsed},
        "token_usage": tokens,
    }


def _run_specialist(state: AgentState, tool_func, agent_key: str, agent_label: str) -> dict:
    """Shared logic for all 4 specialist nodes to avoid repeating timing/token bookkeeping.
    Returns only this node's own contribution (not the full accumulated state) so that
    multiple specialists can run in parallel in the same graph step safely."""
    answer, new_logs, elapsed, tokens = run_tool_agent_with_log(
        state["request"], tool_func, agent_label
    )
    return {
        "agent_results": {agent_key: answer},
        "logs": new_logs,
        "timings": {agent_key: elapsed},
        "token_usage": tokens,
    }


def alarm_node(state: AgentState) -> dict:
    """Runs the alarm specialist agent."""
    return _run_specialist(state, get_alarm_history, "alarm_agent", "Alarm Agent")


def asset_node(state: AgentState) -> dict:
    """Runs the asset specialist agent."""
    return _run_specialist(state, get_asset_details, "asset_agent", "Asset Agent")


def documentation_node(state: AgentState) -> dict:
    """Runs the documentation specialist agent."""
    return _run_specialist(state, get_sop, "documentation_agent", "Documentation Agent")


def energy_node(state: AgentState) -> dict:
    """Runs the energy specialist agent."""
    return _run_specialist(state, get_energy_data, "energy_agent", "Energy Agent")


def supervisor_node(state: AgentState) -> dict:
    """Synthesizes all specialist results into one final answer."""
    start = time.time()
    context = "\n\n".join([f"{name} said:\n{result}" for name, result in state["agent_results"].items()])
    conversation = memory.get_context()
    prompt = f"""
    You are the Supervisor Agent for an industrial building operations platform.

    Your job is to combine the specialist agents' findings into a professional investigation report.

    Previous Conversation

    {conversation}

    Current Investigation Request

    {state["request"]}

    Specialist Reports

    {context}

    Generate the report in the following format.

    ## Executive Summary
    Briefly summarize the issue.

    ## Findings
    List the important observations from the specialist agents.

    ## Root Cause
    Identify the most likely root cause based on the available evidence.

    ## Recommended Actions
    Provide clear step-by-step recommendations.

    ## Priority
    Choose one:
    - Low
    - Medium
    - High
    - Critical

    ## Confidence
    Provide a confidence percentage (0–100%) with a short explanation.

    Only use the information provided by the specialist agents.
    Do not invent information that is not present in the reports.
    """
    response, err = safe_invoke(model, [HumanMessage(prompt)])

    if err:
        logger.error(f"Supervisor Error: {err}")
        final_answer = (
            "I gathered data from the specialist agents but couldn't synthesize a final "
            f"answer because the model was unreachable ({err}). Raw findings:\n\n{context}"
        )
        tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        logs = [f"[Supervisor] Error calling model: {err}"]
    else:
        final_answer = response.content
        logger.info("Supervisor generated the final investigation report.")
        if final_answer and final_answer.strip():
            memory.add(
                state["request"],
                final_answer
            )
            logger.info("Conversation stored in memory.")
        tokens = extract_tokens(response)
        logs = ["[Supervisor] Synthesized final answer from all specialist reports."]

    elapsed = round(time.time() - start, 2)
    return {
        "final_answer": final_answer,
        "logs": logs,
        "timings": {"supervisor": elapsed},
        "token_usage": tokens,
    }


def no_agents_node(state: AgentState) -> dict:
    """Fallback path for when no specialist agents were selected -- either
    because the request was greeting/small talk (see is_small_talk), or
    because the planner genuinely couldn't decide (e.g. a model error).
    Without this node, the graph would dead-end after the planner and
    silently return an empty final_answer."""
    was_small_talk = any("Detected greeting/small talk" in log for log in state.get("logs", []))

    if was_small_talk:
        answer = (
            "Hi! I'm the AgenticOS investigation assistant. Ask me about an "
            "equipment issue -- e.g. an alarm, an asset's history, energy "
            "usage, or a troubleshooting procedure -- and I'll investigate it."
        )
    else:
        answer = (
            "I wasn't able to determine which specialist agents should handle this "
            "request, so no investigation was run. Please try rephrasing your request."
        )

    return {
        "final_answer": answer,
        "logs": ["[Planner] No agents were selected, so no investigation was run."],
    }


def route_to_agents(state: AgentState) -> list[str]:
    """Conditional edge: decides which specialist node(s) to run based on the
    Planner's choice. Falls back to a dedicated node if the planner picked
    nothing, so the graph always reaches an end state with a final_answer."""
    return state["chosen_agents"] or ["no_agents"]


graph = StateGraph(AgentState)

graph.add_node("planner", planner_node)
graph.add_node("alarm_agent", alarm_node)
graph.add_node("asset_agent", asset_node)
graph.add_node("documentation_agent", documentation_node)
graph.add_node("energy_agent", energy_node)
graph.add_node("supervisor", supervisor_node)
graph.add_node("no_agents", no_agents_node)

graph.set_entry_point("planner")

graph.add_conditional_edges(
    "planner",
    route_to_agents,
    ["alarm_agent", "asset_agent", "documentation_agent", "energy_agent", "no_agents"]
)

graph.add_edge("alarm_agent", "supervisor")
graph.add_edge("asset_agent", "supervisor")
graph.add_edge("documentation_agent", "supervisor")
graph.add_edge("energy_agent", "supervisor")
graph.add_edge("supervisor", END)
graph.add_edge("no_agents", END)

app = graph.compile()

if __name__ == "__main__":
    initial_state = {
        "request": "Investigate why AHU-01 is consuming more energy today.",
        "chosen_agents": [],
        "agent_results": {},
        "final_answer": "",
        "logs": [],
        "timings": {},
        "token_usage": {}
    }

    result = app.invoke(initial_state)

    print("=== Reasoning Log ===")
    for entry in result["logs"]:
        print(entry)

    print("\n=== Timings ===")
    print(result["timings"])

    print("\n=== Token Usage ===")
    print(result["token_usage"])

    print("\n=== Final Answer ===")
    print(result["final_answer"])