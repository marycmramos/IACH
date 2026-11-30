"""Laboratory Agent unit tests: synthetic data, no live IAedu requests."""
import json
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from agents.laboratory import laboratory_agent as lab

PID = 101


@pytest.fixture(autouse=True)
def synthetic_data(monkeypatch):
    summary = {f"{name}_{stat}": None for name in lab.LABS for stat in lab.LAB_STATS}
    summary.update(patientunitstayid=PID, BUN_first=12., BUN_last=18., sodium_last=140.)
    empty = {k: None for k in summary}
    empty["patientunitstayid"] = 102
    monkeypatch.setattr(lab, "lab_df", pd.DataFrame([summary, empty]).set_index("patientunitstayid", drop=False))
    rows = [
        (PID, "BUN", 12, 0), (PID, "BUN", 14, 0),
        (PID, "BUN", 18, 60), (PID, "BUN", 18, 60),
        (PID, "creatinine", 2, 0), (PID, "creatinine", 1, 60),
        (PID, "glucose", 100, 0), (PID, "glucose", 100, 60),
        (PID, "sodium", 140, 0), (PID, "potassium", "invalid", 0),
        (999, "BUN", 999, 120),
    ]
    monkeypatch.setattr(lab, "lab_raw_df", pd.DataFrame(rows, columns=["patientunitstayid", "labname", "labresult", "labresultoffset"]))
    monkeypatch.setattr(lab, "LAB_RANGES_VALIDATED", False)
    monkeypatch.setattr(lab, "ask_iaedu", Mock(side_effect=AssertionError("Unexpected LLM call")))


def test_get_data():
    data = lab.get_lab_data(PID)
    assert data["BUN_last"] == 18
    assert data["creatinine_last"] is None
    assert "error" in lab.get_lab_data(999)


@pytest.mark.parametrize("value,expected", [(1, True), (1.5, True), (True, False), (None, False), (float("nan"), False), (float("inf"), False), ("1", False)])
def test_numeric(value, expected):
    assert lab.numeric(value) is expected


def test_clean_record():
    assert lab.clean_record({"a": float("inf"), "b": float("nan"), "c": "text"}) == {"a": None, "b": None, "c": "text"}


def test_ranges_disabled():
    result = lab.evaluate_lab_ranges({"BUN_last": 99, "sodium_last": None, "glucose_last": True})
    assert result == [{"variable": "BUN_last", "value": 99., "flag": "unknown", "rule_id": None}]


def test_provisional_range_logic(monkeypatch):
    # Exercise optional code only; this does not validate clinical reference ranges.
    monkeypatch.setattr(lab, "LAB_RANGES_VALIDATED", True)
    rows = lab.evaluate_lab_ranges({"BUN_first": 1., "BUN_mean": 7., "BUN_last": 99.})
    assert [r["flag"] for r in rows] == ["low", "within_reference", "elevated"]
    assert all(r["rule_id"] == lab.LAB_REFERENCE_RANGES["BUN"][2] for r in rows)


def test_temporal_patterns():
    rows = {r["variable"]: r for r in lab.analyse_lab_patterns(PID, {})}
    bun = rows["BUN"]
    assert bun["first_value"] == 13
    assert bun["last_value"] == 18
    assert bun["value"] == 5
    assert bun["distinct_timepoints"] == 2
    assert bun["raw_measurements"] == 4
    assert bun["repeated_timestamps"] == 2
    assert bun["conflicting_timestamps"] == 1
    assert bun["change_status"] == "increased"
    assert rows["creatinine"]["change_status"] == "decreased"
    assert rows["glucose"]["change_status"] == "no_net_change"
    assert rows["sodium"]["change_status"] == "insufficient_timepoints"
    assert rows["sodium"]["value"] is None
    assert "potassium" not in rows
    assert "not evidence of a sustained trend" in bun["interpretation_limit"]
    assert lab.analyse_lab_patterns(102, {}) == []


def test_missing_patient_and_missing_measurements():
    for patient, status in [(999, "error"), (102, "insufficient_data")]:
        result = lab.run_lab_agent(patient)
        assert result.status == result.agent_output.status == status
        assert result.agent_output.findings == []
    lab.ask_iaedu.assert_not_called()


def report():
    return {"patient_id": PID, "status": "success", "findings": [
        {"variable": "BUN_last", "value": 18., "flag": "unknown", "rule_id": None}]}


@pytest.mark.parametrize("fenced", [False, True])
def test_valid_llm_selection(monkeypatch, fenced):
    response = json.dumps(report())
    if fenced:
        response = f"```json\n{response}\n```"
    client = Mock(return_value=response)
    monkeypatch.setattr(lab, "ask_iaedu", client)
    result = lab.run_lab_agent(PID)
    assert result.status == "success"
    assert result.agent_output.model_dump() == report()
    assert result.patterns
    client.assert_called_once()
    assert "Precomputed evaluations" in client.call_args.args[0]


@pytest.mark.parametrize("case", ["wrong_id", "error_status", "duplicate", "invented", "changed_value", "changed_flag", "changed_rule", "insufficient_with_findings", "extra_field", "bad_json"])
def test_reject_invalid_llm_output(monkeypatch, case):
    data = report()
    finding = data["findings"][0]
    if case == "wrong_id": data["patient_id"] = 999
    elif case == "error_status": data["status"] = "error"
    elif case == "duplicate": data["findings"].append(finding.copy())
    elif case == "invented": finding["variable"] = "invented"
    elif case == "changed_value": finding["value"] = 99.
    elif case == "changed_flag": finding["flag"] = "elevated"
    elif case == "changed_rule": finding["rule_id"] = "fake"
    elif case == "insufficient_with_findings": data["status"] = "insufficient_data"
    elif case == "extra_field": data["unexpected"] = True
    monkeypatch.setattr(lab, "ask_iaedu", Mock(return_value="not JSON" if case == "bad_json" else json.dumps(data)))
    result = lab.run_lab_agent(PID)
    assert result.status == "error"
    assert result.agent_output.findings == []
    assert result.error_message
    assert result.raw_data["BUN_last"] == 18


@pytest.mark.parametrize("status", ["success", "insufficient_data"])
def test_empty_selection_allowed(monkeypatch, status):
    monkeypatch.setattr(lab, "ask_iaedu", Mock(return_value=json.dumps({"patient_id": PID, "status": status, "findings": []})))
    assert lab.run_lab_agent(PID).status == status


def test_network_failure(monkeypatch):
    monkeypatch.setattr(lab, "ask_iaedu", Mock(side_effect=requests.Timeout("timeout")))
    result = lab.run_lab_agent(PID)
    assert result.status == "error"
    assert "Timeout" in result.error_message
    assert result.agent_output.findings == []


@pytest.mark.parametrize("lines,expected", [
    ([b": comment", "event: message", "", "bad json", "data: []", 'data: {"type":"token","content":"hello"}', 'data: {"choices":[{"delta":{"content":" world"}}]}', "data: [DONE]"], "hello world"),
    (['{"type":"token","content":"partial"}', '{"type":"message","content":{"content":"final"}}'], "final"),
])
def test_sse_stream(monkeypatch, lines, expected):
    # Restore the real parser while keeping the HTTP transport mocked.
    response = Mock()
    response.iter_lines.return_value = iter(lines)
    context = Mock()
    context.__enter__ = Mock(return_value=response)
    context.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(lab.requests, "post", Mock(return_value=context))
    assert REAL_ASK("synthetic prompt") == expected
    response.raise_for_status.assert_called_once()


@pytest.mark.parametrize("lines,error", [(['data: {"type":"error","content":"failed"}'], RuntimeError), (["data: [DONE]"], ValueError)])
def test_sse_errors(monkeypatch, lines, error):
    response = Mock()
    response.iter_lines.return_value = iter(lines)
    context = Mock()
    context.__enter__ = Mock(return_value=response)
    context.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(lab.requests, "post", Mock(return_value=context))
    with pytest.raises(error):
        REAL_ASK("synthetic prompt")


REAL_ASK = lab.ask_iaedu