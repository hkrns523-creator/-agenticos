import streamlit as st
from graph_agent import app

st.set_page_config(page_title="AgenticOS", layout="wide", page_icon="🤖")

st.title("🤖 AgenticOS — Multi-Agent Operations Intelligence Platform")
st.caption("Planner → Specialist Agents → Supervisor, powered by a local open-source LLM")

with st.sidebar:
    st.header("Submit a Request")
    user_request = st.text_area(
        "Describe the issue to investigate:",
        "Investigate why AHU-01 is showing a high supply air temperature alarm and suggest next steps.",
        height=120
    )
    submit = st.button("🚀 Run Investigation", use_container_width=True)

AGENT_DISPLAY_NAMES = {
    "planner": "Planner",
    "alarm_agent": "Alarm Agent",
    "asset_agent": "Asset Agent",
    "documentation_agent": "Documentation Agent",
    "energy_agent": "Energy Agent",
    "supervisor": "Supervisor",
    "no_agents": "No Agents Selected",
}

if submit:
    initial_state = {
        "request": user_request,
        "chosen_agents": [],
        "agent_results": {},
        "final_answer": "",
        "logs": [],
        "timings": {},
        "token_usage": {}
    }

    with st.spinner("Planner is deciding which agents to involve..."):
        result = app.invoke(initial_state)

    # If the planner couldn't pick any agents, the graph takes the "no_agents"
    # fallback path instead of running specialists + the supervisor.
    if result["chosen_agents"]:
        lifecycle_steps = ["planner"] + result["chosen_agents"] + ["supervisor"]
    else:
        lifecycle_steps = ["planner", "no_agents"]

    st.subheader("🔄 Agent Execution Flow")
    cols = st.columns(len(lifecycle_steps))
    for i, step in enumerate(lifecycle_steps):
        with cols[i]:
            elapsed = result["timings"].get(step)
            label = AGENT_DISPLAY_NAMES.get(step, step)
            if elapsed is not None:
                st.success(f"✅ {label}\n\n{elapsed}s")
            else:
                st.info(f"⏳ {label}")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("🧠 Agents Involved")
        for agent_name in result["chosen_agents"]:
            st.success(f"✅ {AGENT_DISPLAY_NAMES.get(agent_name, agent_name)}")

        st.subheader("📜 Reasoning Log")
        for entry in result["logs"]:
            st.text(entry)

        st.subheader("📊 Token & Time Monitor")
        usage = result["token_usage"]
        total_time = sum(result["timings"].values())
        t1, t2 = st.columns(2)
        with t1:
            st.metric("Total Tokens", usage.get("total_tokens", 0))
            st.metric("Prompt Tokens", usage.get("input_tokens", 0))
        with t2:
            st.metric("Total Time", f"{total_time:.2f}s")
            st.metric("Completion Tokens", usage.get("output_tokens", 0))
        if usage.get("total_tokens", 0) == 0:
            st.caption("Note: the local Ollama model used here doesn't report token counts in this setup — 0 reflects missing data, not zero usage.")

    with col2:
        st.subheader("📋 Final Answer")
        st.markdown(result["final_answer"])
else:
    st.info("👈 Enter a request in the sidebar and click **Run Investigation** to begin.")