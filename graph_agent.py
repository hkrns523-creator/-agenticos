from typing import TypedDict
import time
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import StateGraph, END
from abc import ABC, abstractmethod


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


# --- Mock implementations (current) ---

class MockAlarmTool(AlarmTool):
    def get_alarm_history(self, asset_id: str) -> dict:
        return {
            "asset_id": asset_id,
            "alarms": [
                {"type": "High Supply Air Temp", "severity": "Critical"},
                {"type": "Filter Differential Pressure High", "severity": "Warning"}
            ]
        }


class MockAssetTool(AssetTool):
    def get_asset_details(self, asset_id: str) -> dict:
        return {
            "asset_id": asset_id,
            "type": "Air Handling Unit",
            "install_date": "2019-03-15",
            "last_maintenance": "2026-04-10",
            "location": "Building A, Rooftop"
        }


class MockDocumentationTool(DocumentationTool):
    def get_sop(self, topic: str) -> dict:
        return {
            "topic": topic,
            "sop_title": "High Supply Air Temperature Troubleshooting Guide",
            "steps": [
                "Check chilled water valve position",
                "Inspect cooling coil for fouling",
                "Verify supply air sensor calibration"
            ]
        }


class MockEnergyTool(EnergyTool):
    def get_energy_data(self, asset_id: str) -> dict:
        return {
            "asset_id": asset_id,
            "consumption_kwh": 312,
            "vs_7day_avg_pct": 24,
            "peak_demand_kw": 45,
            "trend": "increasing"
        }


# --- Active tool instances ---
alarm_tool = MockAlarmTool()
asset_tool = MockAssetTool()
documentation_tool = MockDocumentationTool()
energy_tool = MockEnergyTool()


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


model = ChatOllama(model="qwen2.5:3b-instruct")


class AgentState(TypedDict):
    request: str
    chosen_agents: list[str]
    agent_results: dict
    final_answer: str
    logs: list[str]
    timings: dict
    token_usage: dict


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


def run_tool_agent_with_log(request: str, tool_func, agent_label: str, logs: list) -> tuple:
    """Runs the tool-calling loop for a tool function, and logs each step.
    Returns (answer, logs, elapsed_seconds, token_usage)."""
    start = time.time()
    tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    agent_model = model.bind_tools([tool_func])
    messages = [HumanMessage(f"Use the {tool_func.__name__} tool to investigate this: {request}")]

    ai_response = agent_model.invoke(messages)
    tokens = add_token_usage(tokens, extract_tokens(ai_response))
    messages.append(ai_response)

    if ai_response.tool_calls:
        tool_call = ai_response.tool_calls[0]
        logs = logs + [f"[{agent_label}] Calling tool '{tool_call['name']}' with args {tool_call['args']}"]
        result = tool_func(**tool_call["args"])
        logs = logs + [f"[{agent_label}] Tool result: {result}"]
        messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
        final_response = agent_model.invoke(messages)
        tokens = add_token_usage(tokens, extract_tokens(final_response))
        answer = final_response.content
    else:
        answer = f"{agent_label} could not retrieve data this time."
        logs = logs + [f"[{agent_label}] Did not call a tool."]

    elapsed = round(time.time() - start, 2)
    return answer, logs, elapsed, tokens


def planner_node(state: AgentState) -> dict:
    """Decides which specialist agents should handle the request."""
    start = time.time()

    def assign_agents(agent_names: list[str], reason: str) -> dict:
        """Decide which specialist agents should handle this request.
        agent_names must be chosen from: 'asset_agent', 'alarm_agent', 'documentation_agent', 'energy_agent'.
        """
        return {"agents": agent_names, "reason": reason}

    planner = model.bind_tools([assign_agents])
    messages = [HumanMessage(
        f"A user submitted this request: '{state['request']}'. "
        f"Use the assign_agents tool to decide which specialist agents should handle it."
    )]
    response = planner.invoke(messages)
    tokens = extract_tokens(response)

    logs = state.get("logs", [])
    if response.tool_calls:
        chosen = response.tool_calls[0]["args"]["agent_names"]
        reason = response.tool_calls[0]["args"]["reason"]
        logs = logs + [f"[Planner] Decided to run: {chosen}. Reason: {reason}"]
    else:
        chosen = []
        logs = logs + ["[Planner] Could not decide on agents this time."]

    elapsed = round(time.time() - start, 2)
    timings = {**state.get("timings", {}), "planner": elapsed}
    token_usage = add_token_usage(state.get("token_usage", {}), tokens)

    return {"chosen_agents": chosen, "logs": logs, "timings": timings, "token_usage": token_usage}


def _run_specialist(state: AgentState, tool_func, agent_key: str, agent_label: str) -> dict:
    """Shared logic for all 4 specialist nodes to avoid repeating timing/token bookkeeping."""
    answer, logs, elapsed, tokens = run_tool_agent_with_log(
        state["request"], tool_func, agent_label, state.get("logs", [])
    )
    updated_results = {**state.get("agent_results", {}), agent_key: answer}
    timings = {**state.get("timings", {}), agent_key: elapsed}
    token_usage = add_token_usage(state.get("token_usage", {}), tokens)
    return {"agent_results": updated_results, "logs": logs, "timings": timings, "token_usage": token_usage}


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
    prompt = (
        f"A user asked: '{state['request']}'\n\n"
        f"The following specialist agents investigated and reported back:\n\n{context}\n\n"
        f"Synthesize these findings into one clear, well-organized final answer, "
        f"including a summary, probable causes, and recommended next steps."
    )
    response = model.invoke([HumanMessage(prompt)])
    tokens = extract_tokens(response)

    logs = state.get("logs", []) + ["[Supervisor] Synthesized final answer from all specialist reports."]
    elapsed = round(time.time() - start, 2)
    timings = {**state.get("timings", {}), "supervisor": elapsed}
    token_usage = add_token_usage(state.get("token_usage", {}), tokens)

    return {"final_answer": response.content, "logs": logs, "timings": timings, "token_usage": token_usage}


def route_to_agents(state: AgentState) -> list[str]:
    """Conditional edge: decides which specialist node(s) to run based on the Planner's choice."""
    return state["chosen_agents"]


graph = StateGraph(AgentState)

graph.add_node("planner", planner_node)
graph.add_node("alarm_agent", alarm_node)
graph.add_node("asset_agent", asset_node)
graph.add_node("documentation_agent", documentation_node)
graph.add_node("energy_agent", energy_node)
graph.add_node("supervisor", supervisor_node)

graph.set_entry_point("planner")

graph.add_conditional_edges(
    "planner",
    route_to_agents,
    ["alarm_agent", "asset_agent", "documentation_agent", "energy_agent"]
)

graph.add_edge("alarm_agent", "supervisor")
graph.add_edge("asset_agent", "supervisor")
graph.add_edge("documentation_agent", "supervisor")
graph.add_edge("energy_agent", "supervisor")
graph.add_edge("supervisor", END)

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