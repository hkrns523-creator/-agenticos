from typing import TypedDict
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import StateGraph, END

model = ChatOllama(model="qwen2.5:3b-instruct")


class AgentState(TypedDict):
    request: str
    chosen_agents: list[str]
    agent_results: dict
    final_answer: str
    logs: list[str]


def get_alarm_history(asset_id: str) -> dict:
    """Get recent alarm history for a given asset ID."""
    return {
        "asset_id": asset_id,
        "alarms": [
            {"type": "High Supply Air Temp", "severity": "Critical"},
            {"type": "Filter Differential Pressure High", "severity": "Warning"}
        ]
    }


def get_asset_details(asset_id: str) -> dict:
    """Get details about a physical asset given its ID."""
    return {
        "asset_id": asset_id,
        "type": "Air Handling Unit",
        "install_date": "2019-03-15",
        "last_maintenance": "2026-04-10",
        "location": "Building A, Rooftop"
    }


def get_sop(topic: str) -> dict:
    """Get a standard operating procedure (SOP) relevant to a given topic."""
    return {
        "topic": topic,
        "sop_title": "High Supply Air Temperature Troubleshooting Guide",
        "steps": [
            "Check chilled water valve position",
            "Inspect cooling coil for fouling",
            "Verify supply air sensor calibration"
        ]
    }


def run_tool_agent_with_log(request: str, tool_func, agent_label: str, logs: list) -> tuple:
    """Runs the tool-calling loop for a tool function, and logs each step."""
    agent_model = model.bind_tools([tool_func])
    messages = [HumanMessage(f"Use the {tool_func.__name__} tool to investigate this: {request}")]

    ai_response = agent_model.invoke(messages)
    messages.append(ai_response)

    if ai_response.tool_calls:
        tool_call = ai_response.tool_calls[0]
        logs = logs + [f"[{agent_label}] Calling tool '{tool_call['name']}' with args {tool_call['args']}"]
        result = tool_func(**tool_call["args"])
        logs = logs + [f"[{agent_label}] Tool result: {result}"]
        messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
        final_response = agent_model.invoke(messages)
        answer = final_response.content
    else:
        answer = f"{agent_label} could not retrieve data this time."
        logs = logs + [f"[{agent_label}] Did not call a tool."]

    return answer, logs


def planner_node(state: AgentState) -> dict:
    """Decides which specialist agents should handle the request."""
    def assign_agents(agent_names: list[str], reason: str) -> dict:
        """Decide which specialist agents should handle this request.
        agent_names must be chosen from: 'asset_agent', 'alarm_agent', 'documentation_agent'.
        """
        return {"agents": agent_names, "reason": reason}

    planner = model.bind_tools([assign_agents])
    messages = [HumanMessage(
        f"A user submitted this request: '{state['request']}'. "
        f"Use the assign_agents tool to decide which specialist agents should handle it."
    )]
    response = planner.invoke(messages)

    logs = state.get("logs", [])
    if response.tool_calls:
        chosen = response.tool_calls[0]["args"]["agent_names"]
        reason = response.tool_calls[0]["args"]["reason"]
        logs = logs + [f"[Planner] Decided to run: {chosen}. Reason: {reason}"]
    else:
        chosen = []
        logs = logs + ["[Planner] Could not decide on agents this time."]

    return {"chosen_agents": chosen, "logs": logs}


def alarm_node(state: AgentState) -> dict:
    """Runs the alarm specialist agent."""
    answer, logs = run_tool_agent_with_log(state["request"], get_alarm_history, "Alarm Agent", state.get("logs", []))
    updated_results = {**state.get("agent_results", {}), "alarm_agent": answer}
    return {"agent_results": updated_results, "logs": logs}


def asset_node(state: AgentState) -> dict:
    """Runs the asset specialist agent."""
    answer, logs = run_tool_agent_with_log(state["request"], get_asset_details, "Asset Agent", state.get("logs", []))
    updated_results = {**state.get("agent_results", {}), "asset_agent": answer}
    return {"agent_results": updated_results, "logs": logs}


def documentation_node(state: AgentState) -> dict:
    """Runs the documentation specialist agent."""
    answer, logs = run_tool_agent_with_log(state["request"], get_sop, "Documentation Agent", state.get("logs", []))
    updated_results = {**state.get("agent_results", {}), "documentation_agent": answer}
    return {"agent_results": updated_results, "logs": logs}


def supervisor_node(state: AgentState) -> dict:
    """Synthesizes all specialist results into one final answer."""
    context = "\n\n".join([f"{name} said:\n{result}" for name, result in state["agent_results"].items()])
    prompt = (
        f"A user asked: '{state['request']}'\n\n"
        f"The following specialist agents investigated and reported back:\n\n{context}\n\n"
        f"Synthesize these findings into one clear, well-organized final answer, "
        f"including a summary, probable causes, and recommended next steps."
    )
    response = model.invoke([HumanMessage(prompt)])
    logs = state.get("logs", []) + ["[Supervisor] Synthesized final answer from all specialist reports."]
    return {"final_answer": response.content, "logs": logs}


def route_to_agents(state: AgentState) -> list[str]:
    """Conditional edge: decides which specialist node(s) to run based on the Planner's choice."""
    return state["chosen_agents"]


graph = StateGraph(AgentState)

graph.add_node("planner", planner_node)
graph.add_node("alarm_agent", alarm_node)
graph.add_node("asset_agent", asset_node)
graph.add_node("documentation_agent", documentation_node)
graph.add_node("supervisor", supervisor_node)

graph.set_entry_point("planner")

graph.add_conditional_edges(
    "planner",
    route_to_agents,
    ["alarm_agent", "asset_agent", "documentation_agent"]
)

graph.add_edge("alarm_agent", "supervisor")
graph.add_edge("asset_agent", "supervisor")
graph.add_edge("documentation_agent", "supervisor")
graph.add_edge("supervisor", END)

app = graph.compile()

if __name__ == "__main__":
    initial_state = {
        "request": "Investigate why AHU-01 is showing a high supply air temperature alarm and suggest next steps.",
        "chosen_agents": [],
        "agent_results": {},
        "final_answer": "",
        "logs": []
    }

    result = app.invoke(initial_state)

    print("=== Reasoning Log ===")
    for entry in result["logs"]:
        print(entry)

    print("\n=== Final Answer ===")
    print(result["final_answer"])