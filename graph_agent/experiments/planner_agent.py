from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage

model = ChatOllama(model="qwen2.5:3b-instruct")


def get_alarm_history(asset_id: str) -> dict:
    """Get recent alarm history for a given asset ID."""
    return {
        "asset_id": asset_id,
        "alarms": [
            {"type": "High Supply Air Temp", "severity": "Critical"},
            {"type": "Filter Differential Pressure High", "severity": "Warning"}
        ]
    }


def run_alarm_agent(request: str) -> str:
    """Runs the alarm specialist agent: checks alarm history and answers based on it."""
    agent_model = model.bind_tools([get_alarm_history])
    messages = [HumanMessage(f"Use the get_alarm_history tool to investigate this: {request}")]

    ai_response = agent_model.invoke(messages)
    messages.append(ai_response)

    if ai_response.tool_calls:
        tool_call = ai_response.tool_calls[0]
        result = get_alarm_history(tool_call["args"]["asset_id"])
        messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
        final_response = agent_model.invoke(messages)
        return final_response.content
    else:
        return "Alarm agent could not retrieve data this time."


def get_asset_details(asset_id: str) -> dict:
    """Get details about a physical asset given its ID."""
    return {
        "asset_id": asset_id,
        "type": "Air Handling Unit",
        "install_date": "2019-03-15",
        "last_maintenance": "2026-04-10",
        "location": "Building A, Rooftop"
    }


def run_asset_agent(request: str) -> str:
    """Runs the asset specialist agent: retrieves asset details and answers based on them."""
    agent_model = model.bind_tools([get_asset_details])
    messages = [HumanMessage(f"Use the get_asset_details tool to investigate this: {request}")]

    ai_response = agent_model.invoke(messages)
    messages.append(ai_response)

    if ai_response.tool_calls:
        tool_call = ai_response.tool_calls[0]
        result = get_asset_details(tool_call["args"]["asset_id"])
        messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
        final_response = agent_model.invoke(messages)
        return final_response.content
    else:
        return "Asset agent could not retrieve data this time."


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


def run_documentation_agent(request: str) -> str:
    """Runs the documentation specialist agent: retrieves relevant SOPs and answers based on them."""
    agent_model = model.bind_tools([get_sop])
    messages = [HumanMessage(f"Use the get_sop tool to investigate this: {request}")]

    ai_response = agent_model.invoke(messages)
    messages.append(ai_response)

    if ai_response.tool_calls:
        tool_call = ai_response.tool_calls[0]
        result = get_sop(tool_call["args"]["topic"])
        messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
        final_response = agent_model.invoke(messages)
        return final_response.content
    else:
        return "Documentation agent could not retrieve data this time."


def assign_agents(agent_names: list[str], reason: str) -> dict:
    """Decide which specialist agents should handle this request.
    
    agent_names must be chosen from: 'asset_agent', 'alarm_agent', 'documentation_agent'.
    reason explains why these agents were chosen.
    """
    return {"agents": agent_names, "reason": reason}


planner = model.bind_tools([assign_agents])

messages = [
    HumanMessage(
        "A user submitted this request: 'Investigate why AHU-01 is showing a high supply air temperature alarm and suggest next steps.' "
        "Use the assign_agents tool to decide which specialist agents should handle it."
    )
]

response = planner.invoke(messages)
print(response.tool_calls)

agent_functions = {
    "alarm_agent": run_alarm_agent,
    "asset_agent": run_asset_agent,
    "documentation_agent": run_documentation_agent
}


def run_supervisor(original_request: str, agent_results: dict) -> str:
    """Synthesizes results from multiple specialist agents into one final answer."""
    context = "\n\n".join([f"{name} said:\n{result}" for name, result in agent_results.items()])
    prompt = (
        f"A user asked: '{original_request}'\n\n"
        f"The following specialist agents investigated and reported back:\n\n{context}\n\n"
        f"Synthesize these findings into one clear, well-organized final answer for the user, "
        f"including a summary, probable causes, and recommended next steps."
    )
    supervisor_response = model.invoke([HumanMessage(prompt)])
    return supervisor_response.content


if response.tool_calls:
    plan = response.tool_calls[0]["args"]
    chosen_agents = plan["agent_names"]
    print(f"Planner chose: {chosen_agents}")
    print(f"Reason: {plan['reason']}\n")

    agent_results = {}
    original_request = "Investigate why AHU-01 is showing a high supply air temperature alarm and suggest next steps."

    for agent_name in chosen_agents:
        if agent_name in agent_functions:
            print(f"--- Running {agent_name} ---")
            result = agent_functions[agent_name](original_request)
            agent_results[agent_name] = result
            print(result, "\n")

    print("=== Supervisor Final Answer ===")
    final_answer = run_supervisor(original_request, agent_results)
    print(final_answer)