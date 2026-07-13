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


model_with_tools = model.bind_tools([get_alarm_history])

messages = [
    HumanMessage("Use the get_alarm_history tool to check asset AHU-01, then explain why it might be alarming.")
]

ai_response = model_with_tools.invoke(messages)
messages.append(ai_response)

if ai_response.tool_calls:
    tool_call = ai_response.tool_calls[0]
    result = get_alarm_history(tool_call["args"]["asset_id"])
    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    final_response = model_with_tools.invoke(messages)
    print(final_response.content)
else:
    print("Model did not call the tool this time.")