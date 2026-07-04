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

if submit:
    initial_state = {
        "request": user_request,
        "chosen_agents": [],
        "agent_results": {},
        "final_answer": "",
        "logs": []
    }

    with st.spinner("Planner is deciding which agents to involve..."):
        result = app.invoke(initial_state)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("🧠 Agents Involved")
        for agent_name in result["chosen_agents"]:
            st.success(f"✅ {agent_name.replace('_', ' ').title()}")

        st.subheader("📜 Reasoning Log")
        for entry in result["logs"]:
            st.text(entry)

    with col2:
        st.subheader("📋 Final Answer")
        st.markdown(result["final_answer"])
else:
    st.info("👈 Enter a request in the sidebar and click **Run Investigation** to begin.")