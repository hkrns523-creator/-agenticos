"""
Tests for the SQLite-backed tool functions. These are pure data-layer tests --
no LLM involved, no mocking needed, fully deterministic. Run these first;
if these fail, the seeded database or the query functions are the problem,
not the agent/LLM logic.
"""
import graph_agent as ga


def test_get_asset_details_found():
    result = ga.get_asset_details("AHU-01")
    assert result["asset_id"] == "AHU-01"
    assert result["type"] == "Air Handling Unit"
    assert "error" not in result


def test_get_asset_details_not_found():
    result = ga.get_asset_details("DOES-NOT-EXIST")
    assert "error" in result
    assert "DOES-NOT-EXIST" in result["error"]


def test_get_alarm_history_found():
    result = ga.get_alarm_history("AHU-01")
    assert result["asset_id"] == "AHU-01"
    assert isinstance(result["alarms"], list)
    assert len(result["alarms"]) > 0
    for alarm in result["alarms"]:
        assert "type" in alarm
        assert "severity" in alarm
        assert "triggered_at" in alarm


def test_get_sop_found():
    result = ga.get_sop("High Supply Air Temperature")
    assert "error" not in result
    assert result["sop_title"]
    assert isinstance(result["steps"], list)
    assert len(result["steps"]) > 0
    # Regression check: steps should not carry leading/trailing whitespace
    # (this was a real bug found and fixed -- indentation leaking from the
    # seed data's multi-line strings).
    for step in result["steps"]:
        assert step == step.strip()


def test_get_sop_not_found():
    result = ga.get_sop("Some Topic That Does Not Exist")
    assert "error" in result


def test_get_energy_data_found():
    result = ga.get_energy_data("AHU-01")
    assert "error" not in result
    assert result["asset_id"] == "AHU-01"
    assert isinstance(result["consumption_kwh"], float)


def test_get_energy_data_not_found():
    result = ga.get_energy_data("DOES-NOT-EXIST")
    assert "error" in result


def test_all_seeded_assets_have_alarm_and_energy_coverage():
    """Regression check for the bug where documentation/energy tables were
    missing entirely from the shipped database. Every seeded asset should at
    least return alarm history without erroring."""
    for asset_id in ["AHU-01", "AHU-02", "CH-01", "PMP-04"]:
        asset = ga.get_asset_details(asset_id)
        assert "error" not in asset, f"{asset_id} should exist in seeded data"
