import streamlit as st
from graph_agent import app, memory

st.set_page_config(
    page_title="AgenticOS",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AgenticOS")
st.caption(
    "Multi-Agent Operations Intelligence Platform | Planner → Specialist Agents → Supervisor"
)

st.divider()

# ---------------- Sidebar ---------------- #

with st.sidebar:
    
    st.header("⚙️ Investigation Console")

    st.success("🟢 Ollama Connected")

    st.markdown("---")

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        memory.clear()
        st.success("Conversation memory cleared.")

    st.markdown("### Investigation Request")

    user_request = st.text_area(
        "Describe the issue",
        value="Investigate why AHU-01 is showing a high supply air temperature alarm and suggest next steps.",
        height=140
    )

    submit = st.button(
        "🚀 Run Investigation",
        use_container_width=True
    )

st.divider()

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

    with st.spinner("🔍 Planner is analyzing your request..."):
        result = app.invoke(initial_state)

    st.success("✅ Investigation Completed")

    if result["chosen_agents"]:
        lifecycle_steps = (
            ["planner"]
            + result["chosen_agents"]
            + ["supervisor"]
        )
    else:
        lifecycle_steps = ["planner", "no_agents"]

    # ---------------- Agent Flow ---------------- #

    st.subheader("🔄 Agent Execution Flow")

    cols = st.columns(len(lifecycle_steps))

    for i, step in enumerate(lifecycle_steps):
        with cols[i]:
            elapsed = result["timings"].get(step)
            if elapsed is None:
                elapsed = "-"

            st.info(
                f"""
**{AGENT_DISPLAY_NAMES.get(step, step)}**

⏱ {elapsed} sec
"""
            )

    st.divider()

    left, right = st.columns([1, 2])

    # ---------------- Left Panel ---------------- #

    with left:
        st.subheader("🧠 Agents Used")

        if result["chosen_agents"]:
            for agent in result["chosen_agents"]:
                st.success(
                    AGENT_DISPLAY_NAMES.get(agent, agent)
                )

        else:
            st.warning("No specialist agents selected.")

        st.markdown("---")

        st.subheader("📊 Performance")

        usage = result["token_usage"]

        total_time = sum(
            result["timings"].values()
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Total Tokens",
            usage.get("total_tokens", 0)
        )

        c2.metric(
            "Total Time",
            f"{total_time:.2f}s"
        )

        c3, c4 = st.columns(2)

        c3.metric(
            "Prompt Tokens",
            usage.get("input_tokens", 0)
        )

        c4.metric(
            "Completion Tokens",
            usage.get("output_tokens", 0)
        )

        if usage.get("total_tokens", 0) == 0:
            st.caption(
                "Local Ollama does not report token usage."
            )

        st.markdown("---")

        with st.expander("📜 Reasoning Log", expanded=False):

            for log in result["logs"]:
                st.code(log)

        st.markdown("---")

        with st.expander("💬 Conversation Memory", expanded=False):
            history = memory.get_context()
            if history.strip():
                st.text(history)
            else:
                st.info("No conversation history.")

    # ---------------- Right Panel ---------------- #

    with right:
        st.subheader("📋 Investigation Report")
        st.markdown(result["final_answer"])

else:
    st.info(
        "👈 Enter a request in the sidebar and click **Run Investigation**."
    )