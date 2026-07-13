"""
Tests for the LangGraph state machine itself: planner routing, parallel
specialist execution, validation, and fallback behavior. The LLM is mocked
(see conftest.py) but the graph wiring, state reducers, and SQLite lookups
are all real.
"""
import graph_agent as ga
from unittest.mock import patch, MagicMock


def test_single_agent_selected(mock_llm, base_state):
    with mock_llm(planner_agents=["alarm_agent"]):
        result = ga.app.invoke(base_state)
    assert result["chosen_agents"] == ["alarm_agent"]
    assert "alarm_agent" in result["agent_results"]
    assert result["final_answer"]


def test_each_specialist_runs_alone(mock_llm, base_state):
    for agent in ["alarm_agent", "asset_agent", "documentation_agent", "energy_agent"]:
        with mock_llm(planner_agents=[agent]):
            result = ga.app.invoke(dict(base_state))
        assert result["chosen_agents"] == [agent]
        assert list(result["agent_results"].keys()) == [agent]


def test_all_four_agents_run_in_parallel_without_crashing(mock_llm, base_state):
    """Regression test for the InvalidUpdateError bug: when multiple specialist
    agents are selected, LangGraph runs them in parallel in the same step. The
    state fields (agent_results, timings, token_usage, logs) must use proper
    reducers or this raises langgraph.errors.InvalidUpdateError."""
    all_agents = ["alarm_agent", "asset_agent", "documentation_agent", "energy_agent"]
    with mock_llm(planner_agents=all_agents):
        result = ga.app.invoke(base_state)

    assert set(result["chosen_agents"]) == set(all_agents)
    # every agent's result should be present -- none clobbered by another
    assert set(result["agent_results"].keys()) == set(all_agents)
    assert set(result["timings"].keys()) == set(all_agents) | {"planner", "supervisor"}
    # token usage should be SUMMED across all parallel branches + planner + supervisor,
    # not overwritten by whichever branch happened to finish last.
    # Each mocked call contributes 150 total tokens; 4 specialists x 2 calls each
    # + planner (1 call) + supervisor (1 call) = 10 calls x 150 = 1500.
    assert result["token_usage"]["total_tokens"] == 1500
    assert result["final_answer"]


def test_planner_hallucinated_agent_name_is_filtered(mock_llm, base_state):
    """If the model returns an agent name outside the known set, it should be
    silently dropped rather than crashing the router."""
    with mock_llm(planner_agents=["alarm_agent", "totally_made_up_agent"]):
        result = ga.app.invoke(base_state)
    assert result["chosen_agents"] == ["alarm_agent"]
    assert any("Ignored unknown agent" in log for log in result["logs"])


def test_no_agents_selected_falls_back_gracefully(mock_llm, base_state):
    with mock_llm(planner_agents=[]):
        result = ga.app.invoke(base_state)
    assert result["chosen_agents"] == []
    assert result["agent_results"] == {}
    assert "no investigation was run" in result["final_answer"]


def test_small_talk_is_detected_without_calling_llm(base_state):
    """Regression test for a real bug found during manual testing: a plain
    greeting sent after prior investigations existed in memory was
    incorrectly treated as a follow-up and re-ran old findings instead of
    recognizing it as unrelated small talk. This should now be caught by a
    fast, deterministic pre-check before the LLM is even called."""
    ga.memory.clear()
    ga.memory.add("Investigate AHU-01", "AHU-01 has alarms.")
    ga.memory.add("Check CH-01", "CH-01 has alarms too.")

    state = dict(base_state)
    state["request"] = "Hello, how are you?"
    result = ga.app.invoke(state)

    assert result["chosen_agents"] == []
    assert "AHU-01" not in result["final_answer"]
    assert "CH-01" not in result["final_answer"]
    assert result["timings"]["planner"] == 0.0  # never called the LLM
    ga.memory.clear()


def test_is_small_talk_does_not_false_positive_on_real_requests():
    assert ga.is_small_talk("Investigate why AHU-01 is alarming") is False
    assert ga.is_small_talk("Hi, can you check CH-01 alarms?") is False
    assert ga.is_small_talk("hi") is True
    assert ga.is_small_talk("Hello, how are you?") is True


def test_route_to_agents_falls_back_when_empty():
    assert ga.route_to_agents({"chosen_agents": []}) == ["no_agents"]


def test_route_to_agents_returns_chosen_list():
    assert ga.route_to_agents({"chosen_agents": ["alarm_agent", "energy_agent"]}) == [
        "alarm_agent", "energy_agent"
    ]


def test_graph_degrades_gracefully_when_model_unreachable(base_state):
    """Simulates the model being unreachable (e.g. Ollama not running) and
    checks the graph still terminates cleanly with an explanatory final_answer
    instead of raising or hanging. This mocks the failure directly rather than
    relying on whether a real Ollama server happens to be running on the
    machine running the tests -- on a dev machine with Ollama actually
    running, an unmocked call here would just be slow, not degrade at all."""
    with patch.object(ga, "model") as mock_model:
        broken_client = MagicMock()
        broken_client.invoke.side_effect = ConnectionError("Connection refused")
        mock_model.bind_tools.return_value = broken_client
        result = ga.app.invoke(base_state)
    assert result["final_answer"]
    assert result["chosen_agents"] == []
