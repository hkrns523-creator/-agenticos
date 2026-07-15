"""
Regression tests for graph_agent.py.

These tests do NOT require a running Ollama server: every model call goes
through FakeToolCallingModel, a stand-in that implements the same
bind_tools()/invoke() surface the real code relies on, and returns a
scripted sequence of canned responses instead of hitting the network.

Run with:  pytest  (from the graph_agent/ directory, or anywhere - see
conftest.py for why imports work either way)
"""
import sqlite3
import pytest
from langchain_core.messages import AIMessage

import graph_agent


# --- Test doubles -----------------------------------------------------

class FakeToolCallingModel:
    """Mimics the subset of a LangChain chat model's interface the app
    relies on (bind_tools / invoke), returning a scripted sequence of
    responses instead of calling a real LLM."""

    def __init__(self, responses):
        self._responses = list(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if not self._responses:
            raise AssertionError("FakeToolCallingModel ran out of scripted responses")
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def ai_message_with_tool_call(name, args, call_id="call_1", tokens=(10, 5, 15)):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
        usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": tokens[2]},
    )


def ai_message_text(content, tokens=(10, 5, 15)):
    return AIMessage(
        content=content,
        usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": tokens[2]},
    )


# --- Fixtures -----------------------------------------------------------

@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Points graph_agent's DB access at a throwaway SQLite file with a
    minimal schema, so tests never touch the real agenticos.db."""
    db_path = tmp_path / "test.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE assets (asset_id TEXT PRIMARY KEY, type TEXT, "
        "install_date TEXT, last_maintenance TEXT, location TEXT)"
    )
    conn.execute(
        "CREATE TABLE alarms (asset_id TEXT, alarm_type TEXT, severity TEXT, triggered_at TEXT)"
    )
    conn.execute(
        "INSERT INTO assets VALUES ('AHU-01', 'Air Handling Unit', '2019-03-15', '2026-04-10', 'Building A')"
    )
    conn.executemany(
        "INSERT INTO alarms VALUES (?, ?, ?, ?)",
        [
            ("AHU-01", "High Temp", "Critical", "2026-07-09 12:00"),
            ("AHU-01", "Filter Pressure High", "Warning", "2026-07-07 12:00"),
        ],
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(graph_agent, "DB_PATH", str(db_path))
    return db_path


# --- SQLite tool tests ----------------------------------------------------

def test_get_asset_details_found(temp_db):
    tool = graph_agent.SQLiteAssetTool()
    result = tool.get_asset_details("AHU-01")
    assert result["asset_id"] == "AHU-01"
    assert result["type"] == "Air Handling Unit"
    assert "error" not in result


def test_get_asset_details_not_found(temp_db):
    tool = graph_agent.SQLiteAssetTool()
    result = tool.get_asset_details("DOES-NOT-EXIST")
    assert "error" in result
    assert "DOES-NOT-EXIST" in result["error"]


def test_get_asset_details_db_error(monkeypatch):
    # Point at a path whose parent directory doesn't exist -> sqlite3.Error,
    # not an unhandled crash.
    monkeypatch.setattr(graph_agent, "DB_PATH", "/nonexistent-dir/nope.db")
    tool = graph_agent.SQLiteAssetTool()
    result = tool.get_asset_details("AHU-01")
    assert "error" in result


def test_get_alarm_history_ordered_and_limited(temp_db):
    tool = graph_agent.SQLiteAlarmTool()
    result = tool.get_alarm_history("AHU-01", limit=1)
    assert result["asset_id"] == "AHU-01"
    assert len(result["alarms"]) == 1
    assert result["alarms"][0]["type"] == "High Temp"  # most recent first


def test_get_alarm_history_db_error(monkeypatch):
    monkeypatch.setattr(graph_agent, "DB_PATH", "/nonexistent-dir/nope.db")
    tool = graph_agent.SQLiteAlarmTool()
    result = tool.get_alarm_history("AHU-01")
    assert "error" in result


# --- safe_invoke tests ----------------------------------------------------

def test_safe_invoke_success():
    model = FakeToolCallingModel([ai_message_text("hello")])
    response, err = graph_agent.safe_invoke(model, [])
    assert err is None
    assert response.content == "hello"


def test_safe_invoke_catches_exception():
    model = FakeToolCallingModel([ConnectionError("Ollama not reachable")])
    response, err = graph_agent.safe_invoke(model, [])
    assert response is None
    assert "not reachable" in err


# --- planner_node tests ----------------------------------------------------

def test_planner_node_happy_path(monkeypatch):
    response = ai_message_with_tool_call(
        "assign_agents", {"agent_names": ["asset_agent"], "reason": "asks about an asset"}
    )
    monkeypatch.setattr(graph_agent, "model", FakeToolCallingModel([response]))

    result = graph_agent.planner_node({"request": "tell me about AHU-01", "logs": []})

    assert result["chosen_agents"] == ["asset_agent"]
    assert any("Decided to run" in log for log in result["logs"])
    assert result["token_usage"]["total_tokens"] == 15


def test_planner_node_no_tool_call(monkeypatch):
    monkeypatch.setattr(graph_agent, "model", FakeToolCallingModel([ai_message_text("I don't know")]))

    result = graph_agent.planner_node({"request": "???", "logs": []})

    assert result["chosen_agents"] == []
    assert any("Could not decide" in log for log in result["logs"])


def test_planner_node_model_error(monkeypatch):
    monkeypatch.setattr(graph_agent, "model", FakeToolCallingModel([RuntimeError("boom")]))

    result = graph_agent.planner_node({"request": "anything", "logs": []})

    assert result["chosen_agents"] == []
    assert any("Error calling model" in log for log in result["logs"])


# --- run_tool_agent_with_log tests ------------------------------------

def test_run_tool_agent_happy_path(temp_db, monkeypatch):
    tool_call_response = ai_message_with_tool_call(
        "get_asset_details", {"asset_id": "AHU-01"}, tokens=(5, 2, 7)
    )
    final_response = ai_message_text("AHU-01 is an Air Handling Unit.", tokens=(8, 4, 12))
    monkeypatch.setattr(graph_agent, "model", FakeToolCallingModel([tool_call_response, final_response]))

    tool = graph_agent.SQLiteAssetTool()
    answer, logs, elapsed, tokens = graph_agent.run_tool_agent_with_log(
        "tell me about AHU-01", tool.get_asset_details, "Asset Agent", []
    )

    assert "Air Handling Unit" in answer
    assert tokens["total_tokens"] == 19
    assert any("Calling tool" in log for log in logs)


def test_run_tool_agent_no_tool_call(monkeypatch):
    monkeypatch.setattr(graph_agent, "model", FakeToolCallingModel([ai_message_text("nothing to do")]))
    tool = graph_agent.SQLiteAssetTool()

    answer, logs, elapsed, tokens = graph_agent.run_tool_agent_with_log(
        "vague request", tool.get_asset_details, "Asset Agent", []
    )

    assert "could not retrieve data" in answer
    assert any("Did not call a tool" in log for log in logs)


def test_run_tool_agent_first_call_errors(monkeypatch):
    monkeypatch.setattr(graph_agent, "model", FakeToolCallingModel([RuntimeError("no connection")]))
    tool = graph_agent.SQLiteAssetTool()

    answer, logs, elapsed, tokens = graph_agent.run_tool_agent_with_log(
        "tell me about AHU-01", tool.get_asset_details, "Asset Agent", []
    )

    assert "model was unreachable" in answer
    assert tokens == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def test_run_tool_agent_second_call_errors(temp_db, monkeypatch):
    tool_call_response = ai_message_with_tool_call("get_asset_details", {"asset_id": "AHU-01"})
    monkeypatch.setattr(
        graph_agent, "model", FakeToolCallingModel([tool_call_response, RuntimeError("dropped mid-call")])
    )
    tool = graph_agent.SQLiteAssetTool()

    answer, logs, elapsed, tokens = graph_agent.run_tool_agent_with_log(
        "tell me about AHU-01", tool.get_asset_details, "Asset Agent", []
    )

    assert "could not summarize" in answer


# --- supervisor_node tests --------------------------------------------

def test_supervisor_node_happy_path(monkeypatch):
    monkeypatch.setattr(
        graph_agent, "model", FakeToolCallingModel([ai_message_text("Final synthesized answer.")])
    )
    state = {
        "request": "what's going on with AHU-01?",
        "agent_results": {"asset_agent": "AHU-01 is an AHU."},
        "logs": [],
        "timings": {},
        "token_usage": {},
    }
    result = graph_agent.supervisor_node(state)
    assert result["final_answer"] == "Final synthesized answer."
    assert "supervisor" in result["timings"]


def test_supervisor_node_model_error(monkeypatch):
    monkeypatch.setattr(graph_agent, "model", FakeToolCallingModel([RuntimeError("offline")]))
    state = {
        "request": "what's going on?",
        "agent_results": {"asset_agent": "some findings"},
        "logs": [],
        "timings": {},
        "token_usage": {},
    }
    result = graph_agent.supervisor_node(state)
    assert "couldn't synthesize" in result["final_answer"]
    assert "some findings" in result["final_answer"]  # raw findings still surfaced


# --- routing / fallback tests -------------------------------------------

def test_route_to_agents_normal():
    assert graph_agent.route_to_agents({"chosen_agents": ["asset_agent", "alarm_agent"]}) == \
        ["asset_agent", "alarm_agent"]


def test_route_to_agents_fallback():
    assert graph_agent.route_to_agents({"chosen_agents": []}) == ["no_agents"]


def test_no_agents_node():
    result = graph_agent.no_agents_node({"logs": []})
    assert result["final_answer"]
    assert "no investigation was run" in result["final_answer"]
    assert any("No agents were selected" in log for log in result["logs"])


# --- full graph integration tests ---------------------------------------

def test_full_graph_no_agents_path(monkeypatch):
    """Planner fails to pick a tool -> graph should reach END via the
    no_agents fallback instead of dead-ending with an empty final_answer."""
    monkeypatch.setattr(graph_agent, "model", FakeToolCallingModel([ai_message_text("unsure")]))

    result = graph_agent.app.invoke({
        "request": "asdkjhaskjdh",
        "chosen_agents": [],
        "agent_results": {},
        "final_answer": "",
        "logs": [],
        "timings": {},
        "token_usage": {},
    })

    assert result["final_answer"] != ""
    assert "no investigation was run" in result["final_answer"]


def test_full_graph_happy_path(temp_db, monkeypatch):
    planner_response = ai_message_with_tool_call(
        "assign_agents", {"agent_names": ["asset_agent"], "reason": "asset question"}
    )
    specialist_tool_call = ai_message_with_tool_call("get_asset_details", {"asset_id": "AHU-01"})
    specialist_final = ai_message_text("AHU-01 is an Air Handling Unit.")
    supervisor_final = ai_message_text("Summary: AHU-01 is fine.")

    monkeypatch.setattr(
        graph_agent, "model",
        FakeToolCallingModel([planner_response, specialist_tool_call, specialist_final, supervisor_final]),
    )

    result = graph_agent.app.invoke({
        "request": "tell me about AHU-01",
        "chosen_agents": [],
        "agent_results": {},
        "final_answer": "",
        "logs": [],
        "timings": {},
        "token_usage": {},
    })

    assert result["final_answer"] == "Summary: AHU-01 is fine."
    assert "asset_agent" in result["agent_results"]
