import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage
import time

groq_model = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.environ["GROQ_API_KEY"])


def get_alarm_history(asset_id: str) -> dict:
    """Get recent alarm history for a given asset ID."""
    return {
        "asset_id": asset_id,
        "alarms": [
            {"type": "High Supply Air Temp", "severity": "Critical"},
            {"type": "Filter Differential Pressure High", "severity": "Warning"}
        ]
    }


groq_with_tools = groq_model.bind_tools([get_alarm_history])

start = time.time()

messages = [HumanMessage("Why is AHU-01 showing an alarm?")]
ai_response = groq_with_tools.invoke(messages)
messages.append(ai_response)

print("Tool calls:", ai_response.tool_calls)

if ai_response.tool_calls:
    tool_call = ai_response.tool_calls[0]
    result = get_alarm_history(tool_call["args"]["asset_id"])
    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    final_response = groq_with_tools.invoke(messages)
    print(final_response.content)

end = time.time()
print(f"\nTime taken: {end - start:.2f} seconds")

gpt_oss_model = ChatGroq(model="openai/gpt-oss-20b", api_key=os.environ["GROQ_API_KEY"])
gpt_oss_with_tools = gpt_oss_model.bind_tools([get_alarm_history])

start = time.time()
messages = [HumanMessage("Why is AHU-01 showing an alarm?")]
ai_response = gpt_oss_with_tools.invoke(messages)
messages.append(ai_response)

print("GPT-OSS-20B Tool calls:", ai_response.tool_calls)

if ai_response.tool_calls:
    tool_call = ai_response.tool_calls[0]
    result = get_alarm_history(tool_call["args"]["asset_id"])
    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    final_response = gpt_oss_with_tools.invoke(messages)
    print(final_response.content)

end = time.time()
print(f"\nGPT-OSS-20B time taken: {end - start:.2f} seconds")