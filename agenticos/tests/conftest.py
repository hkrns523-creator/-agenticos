"""
Shared pytest fixtures.

The LLM (Ollama) is mocked throughout this test suite so tests run fast,
deterministically, and without requiring a local Ollama server. Everything
BELOW the LLM boundary -- graph routing, state merging, SQLite queries,
memory -- is exercised for real, not mocked.
"""
import sys
import os
from unittest.mock import MagicMock, patch
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import graph_agent as ga


class FakeResponse:
    """Stand-in for a langchain AIMessage response."""

    def __init__(self, tool_calls=None, content=""):
        self.tool_calls = tool_calls or []
        self.content = content
        self.usage_metadata = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}


def planner_response(agent_names, reason="test reason"):
    """Builds a fake planner tool-call response selecting the given agents."""
    def _invoke(messages):
        return FakeResponse(tool_calls=[{
            "name": "assign_agents",
            "args": {"agent_names": agent_names, "reason": reason},
        }])
    return _invoke


def specialist_response(tool_name, tool_args, summary):
    """Builds a fake two-turn specialist response: first a tool call, then a summary."""
    state = {"n": 0}

    def _invoke(messages):
        state["n"] += 1
        if state["n"] == 1:
            return FakeResponse(tool_calls=[{"name": tool_name, "args": tool_args, "id": "call-1"}])
        return FakeResponse(content=summary)
    return _invoke


def supervisor_response(text=None):
    if text is None:
        text = "## Executive Summary\nTest report.\n## Priority\nLow\n## Confidence\n80%"

    def _invoke(messages):
        return FakeResponse(content=text)
    return _invoke


SPECIALIST_TOOL_MAP = {
    "get_alarm_history": ({"asset_id": "AHU-01"}, "Alarm summary for AHU-01."),
    "get_asset_details": ({"asset_id": "AHU-01"}, "Asset details for AHU-01."),
    "get_sop": ({"topic": "High Supply Air Temperature"}, "SOP summary."),
    "get_energy_data": ({"asset_id": "AHU-01"}, "Energy summary for AHU-01."),
}


from contextlib import contextmanager


@pytest.fixture
def mock_llm():
    """Patches graph_agent.model so bind_tools(...) returns a fake client whose
    responses depend on which tool was bound -- lets each test control just the
    planner's agent selection and (optionally) the supervisor's report text.

    Usage:
        with mock_llm(planner_agents=["alarm_agent"]) as m:
            result = ga.app.invoke(state)
    """

    @contextmanager
    def _apply(planner_agents, supervisor_text=None):
        with patch.object(ga, "model") as mock_model:
            def bind_tools_side_effect(tools):
                tool_name = tools[0].__name__ if hasattr(tools[0], "__name__") else tools[0].name
                bound = MagicMock()
                if tool_name == "assign_agents":
                    bound.invoke.side_effect = planner_response(planner_agents)
                elif tool_name in SPECIALIST_TOOL_MAP:
                    args, summary = SPECIALIST_TOOL_MAP[tool_name]
                    bound.invoke.side_effect = specialist_response(tool_name, args, summary)
                else:
                    bound.invoke.side_effect = lambda messages: FakeResponse(content="No data.")
                return bound

            mock_model.bind_tools.side_effect = bind_tools_side_effect
            mock_model.invoke.side_effect = supervisor_response(supervisor_text)
            yield mock_model

    return _apply


@pytest.fixture
def base_state():
    return {
        "request": "Test request",
        "chosen_agents": [],
        "agent_results": {},
        "final_answer": "",
        "logs": [],
        "timings": {},
        "token_usage": {},
    }
