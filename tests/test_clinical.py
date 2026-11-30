"""Clinical Agent tests. No real IAedu requests."""
import json

from agents.clinical import clinical_agent as clinical


def test_clinical_missing_patient():
    result = clinical.run_clinical_agent(999999999)
    assert result.status == "error"
    assert result.agent_output.status == "error"


def test_clinical_valid_selection(monkeypatch):
    patient_id = int(clinical.clinical_df.index[0])
    evidence = clinical.build_clinical_evidence(clinical.get_clinical_data(patient_id))
    if not evidence:
        import pytest
        pytest.skip("Primeiro paciente sem evidência clínica")

    selected = evidence[:2]
    monkeypatch.setattr(clinical, "ask_iaedu", lambda prompt: json.dumps({
        "patient_id": patient_id, "status": "success", "findings": selected
    }))
    result = clinical.run_clinical_agent(patient_id)
    assert result.status == "success"
    assert [f.model_dump() for f in result.agent_output.findings] == selected


def test_clinical_rejects_invented_finding(monkeypatch):
    patient_id = int(clinical.clinical_df.index[0])
    monkeypatch.setattr(clinical, "ask_iaedu", lambda prompt: json.dumps({
        "patient_id": patient_id, "status": "success",
        "findings": [{"category": "admission_diagnosis", "value": "INVENTED DIAGNOSIS"}]
    }))
    result = clinical.run_clinical_agent(patient_id)
    if not result.evidence:
        import pytest
        pytest.skip("Paciente sem evidência; não chama IAedu")
    assert result.status == "error"
    assert result.agent_output.findings == []

# Additional offline tests using synthetic evidence.
from unittest.mock import Mock
import pandas as pd
import numpy as np
import requests
import pytest


agent = clinical
DATAFRAME = "clinical_df"
RUN = agent.run_clinical_agent
ROW = dict(patientunitstayid=101, age=63., gender=" Female ", unit_type="ICU", admission_source="ED", admission_diagnosis="Recorded diagnosis", diagnoses_0_24h="A; B; ", past_history="C")
EMPTY = dict.fromkeys(ROW)
EMPTY["patientunitstayid"] = 102
FINDING = {"category": "age", "value": "63"}
INVENTED = {"value": "999"}
EXTRA_CASES = {"category": {"category": "not_supported"}}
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

@pytest.mark.parametrize("value,expected", [(None,None), ("  ",None), (" x ","x"), (np.nan,None), (np.inf,None), (np.int64(5),5)])
def test_clean_scalar(value,expected):
    assert clinical.clean_scalar(value) == expected

@pytest.mark.parametrize("value,expected", [(None,[]), (np.nan,[]), (" ",[]), (" A ; ; B ",["A","B"]), ([" A ",None,""],["A"])])
def test_parse_list(value,expected):
    assert clinical.parse_list_field(value) == expected

def test_all_evidence_categories(synthetic):
    data = clinical.get_clinical_data(PID)
    assert data["gender"] == "Female"
    assert clinical.build_clinical_evidence(data) == [
        {"category": k,"value": v} for k,v in [("age","63"),("gender","Female"),("unit_type","ICU"),("admission_source","ED"),("admission_diagnosis","Recorded diagnosis"),("diagnosis_0_24h","A"),("diagnosis_0_24h","B"),("past_history","C")]]