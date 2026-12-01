"""Vital Agent tests. No real IAedu requests."""
import json
import pytest

from agents.vital import vital_agent as vital


def _sample():
    for patient_id in vital.vital_df.index:
        patient_id = int(patient_id)
        evaluations = vital.evaluate_vital_ranges(vital.get_vital_data(patient_id))
        if evaluations:
            return patient_id, evaluations
    pytest.skip("Sem pacientes com observações de sinais vitais")


def test_vital_missing_patient():
    result = vital.run_vital_agent(999999999)
    assert result.status == "error"
    assert result.agent_output.status == "error"


def test_vital_valid_selection(monkeypatch):
    patient_id, evaluations = _sample()
    monkeypatch.setattr(vital, "ask_iaedu", lambda prompt: json.dumps({
        "patient_id": patient_id, "status": "success", "findings": evaluations[:2]
    }))
    result = vital.run_vital_agent(patient_id)
    assert result.status == "success"
    assert [f.model_dump() for f in result.agent_output.findings] == evaluations[:2]
    assert all(x.flag == "unknown" for x in result.agent_output.findings) if not vital.RANGES_VALIDATED else True


def test_vital_rejects_fabricated_value(monkeypatch):
    patient_id, evaluations = _sample()
    fake = {**evaluations[0], "value": evaluations[0]["value"] + 9999.0}
    monkeypatch.setattr(vital, "ask_iaedu", lambda prompt: json.dumps({
        "patient_id": patient_id, "status": "success", "findings": [fake]
    }))
    result = vital.run_vital_agent(patient_id)
    assert result.status == "error"
    assert result.agent_output.findings == []

# Additional offline tests using synthetic evidence.
from unittest.mock import Mock
import pandas as pd
import numpy as np
import requests
import pytest


agent = vital
DATAFRAME = "vital_df"
RUN = agent.run_vital_agent
ROW = dict(patientunitstayid=101, hr_min=60., hr_max=100., hr_mean=80., hr_last=90., rr_last=None, spo2_last=98.)
EMPTY = dict.fromkeys(ROW)
EMPTY["patientunitstayid"] = 102
FINDING = {"variable": "hr_last", "value": 90., "flag": "unknown", "rule_id": None}
INVENTED = {"variable": "invented"}
EXTRA_CASES = {"value": {"value": 999.}, "flag": {"flag": "elevated"}, "rule": {"rule_id": "fake"}}
REAL_ASK = agent.ask_iaedu
PID = 101

@pytest.fixture
def synthetic(monkeypatch):
    monkeypatch.setattr(agent, DATAFRAME, pd.DataFrame([ROW, EMPTY]).set_index("patientunitstayid", drop=False))
    monkeypatch.setattr(agent, "ask_iaedu", Mock(side_effect=AssertionError("Unexpected API call")))

def test_synthetic_missing_and_empty(synthetic):
    for pid, status in [(999, "error"), (102, "insufficient_data")]:
        result = RUN(pid)
        assert result.status == result.agent_output.status == status
        assert not result.agent_output.findings
    agent.ask_iaedu.assert_not_called()

def payload():
    return {"patient_id": PID, "status": "success", "findings": [FINDING.copy()]}

@pytest.mark.parametrize("fenced", [False, True])
def test_synthetic_valid(synthetic, monkeypatch, fenced):
    text = json.dumps(payload())
    client = Mock(return_value=f"```json\n{text}\n```" if fenced else text)
    monkeypatch.setattr(agent, "ask_iaedu", client)
    result = RUN(PID)
    assert result.status == "success"
    assert result.agent_output.model_dump() == payload()
    client.assert_called_once()

@pytest.mark.parametrize("status", ["success", "insufficient_data"])
def test_synthetic_empty_selection(synthetic, monkeypatch, status):
    monkeypatch.setattr(agent, "ask_iaedu", Mock(return_value=json.dumps({"patient_id": PID, "status": status, "findings": []})))
    result = RUN(PID)
    assert result.status == status
    assert result.agent_output.findings == []

@pytest.mark.parametrize("case", ["id", "status", "duplicate", "invented", "insufficient", "extra", "json"] + list(EXTRA_CASES))
def test_synthetic_invalid(synthetic, monkeypatch, case):
    data = payload()
    f = data["findings"][0]
    if case == "id": data["patient_id"] = 999
    elif case == "status": data["status"] = "error"
    elif case == "duplicate": data["findings"].append(f.copy())
    elif case == "invented": f.update(INVENTED)
    elif case == "insufficient": data["status"] = "insufficient_data"
    elif case == "extra": data["extra"] = True
    elif case in EXTRA_CASES: f.update(EXTRA_CASES[case])
    monkeypatch.setattr(agent, "ask_iaedu", Mock(return_value="invalid" if case == "json" else json.dumps(data)))
    result = RUN(PID)
    assert result.status == "error"
    assert result.agent_output.findings == []
    assert result.raw_data
    assert result.error_message

def test_synthetic_timeout(synthetic, monkeypatch):
    monkeypatch.setattr(agent, "ask_iaedu", Mock(side_effect=requests.Timeout("timeout")))
    result = RUN(PID)
    assert result.status == "error"
    assert "Timeout" in result.error_message

@pytest.mark.parametrize("lines,expected", [
    ([b": comment", "event: message", "", "bad json", "data: []", 'data: {"type":"token","content":"hello"}', 'data: {"choices":[{"delta":{"content":" world"}}]}', "data: [DONE]"], "hello world"),
    (['{"type":"token","content":"partial"}', '{"type":"message","content":{"content":"final"}}'], "final"),
])
def test_stream_parser(monkeypatch, lines, expected):
    response = Mock()
    response.iter_lines.return_value = iter(lines)
    context = Mock()
    context.__enter__ = Mock(return_value=response)
    context.__exit__ = Mock(return_value=False)
    post = Mock(return_value=context)
    monkeypatch.setattr(agent.requests, "post", post)
    assert REAL_ASK("synthetic prompt") == expected
    response.raise_for_status.assert_called_once()
    assert post.call_args.kwargs["stream"] is True

@pytest.mark.parametrize("lines,error", [(['data: {"type":"error","content":"failed"}'], RuntimeError), (["data: [DONE]"], ValueError)])
def test_stream_errors(monkeypatch, lines, error):
    response = Mock()
    response.iter_lines.return_value = iter(lines)
    context = Mock()
    context.__enter__ = Mock(return_value=response)
    context.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(agent.requests, "post", Mock(return_value=context))
    with pytest.raises(error):
        REAL_ASK("synthetic prompt")

@pytest.mark.parametrize("value,expected", [(1,True),(1.5,True),(True,False),(None,False),(np.nan,False),(np.inf,False),("1",False)])
def test_numeric(value,expected):
    assert vital.numeric(value) is expected

def test_clean_record_synthetic():
    assert vital.clean_record({"a":np.nan,"b":np.inf,"c":np.int64(5),"d":"text"}) == {"a":None,"b":None,"c":5,"d":"text"}

def test_ranges_disabled_synthetic(monkeypatch):
    monkeypatch.setattr(vital,"RANGES_VALIDATED",False)
    assert vital.evaluate_vital_ranges({"hr_last":999.,"rr_last":None,"spo2_last":True,"other_last":7}) == [{"variable":"hr_last","value":999.,"flag":"unknown","rule_id":None}]

def test_optional_range_logic(monkeypatch):
    # Exercise arithmetic only; does not validate the provisional clinical ranges.
    monkeypatch.setattr(vital,"RANGES_VALIDATED",True)
    rows = vital.evaluate_vital_ranges({"hr_min":40.,"hr_mean":80.,"hr_max":120.,"spo2_last":98.})
    assert [r["flag"] for r in rows] == ["low","within_reference","elevated","unknown"]
    assert rows[-1]["rule_id"] is None

def test_patterns_synthetic(synthetic):
    assert vital.analyse_vital_patterns(vital.get_vital_data(PID)) == [
        {"variable":"hr","pattern_type":"observed_range","value":40.,"source_columns":["hr_min","hr_max"]},
        {"variable":"hr","pattern_type":"last_minus_mean","value":10.,"source_columns":["hr_last","hr_mean"]}]

def test_prepared_sao2_columns_are_not_ignored():
    row = {'sao2_min': 90., 'sao2_max': 98., 'temp_mean': 37.}
    assert {x['variable'] for x in vital.evaluate_vital_ranges(row)} == {'spo2_min', 'spo2_max'}
    assert vital.analyse_vital_patterns(row)[0]['value'] == 8.
    assert 'sao2_min' in row


def test_conflicting_oxygen_aliases_rejected():
    with pytest.raises(ValueError, match='Conflicting'):
        vital.normalize_oxygen_columns({'sao2_last': 90., 'spo2_last': 98.})
