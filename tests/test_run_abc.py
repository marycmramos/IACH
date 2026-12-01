import json
import pytest
from evaluation import run_abc as exp


def test_invalid_split(monkeypatch):
    monkeypatch.setattr(exp.audit, '_splits', lambda: {'1': 'train'})
    with pytest.raises(ValueError):
        exp.run_experiment([1])


def test_isolated_failed_case_retained(tmp_path, monkeypatch):
    monkeypatch.setattr(exp, 'ROOT', tmp_path)
    monkeypatch.setattr(exp.audit, '_splits', lambda: {'1': 'test'})
    monkeypatch.setattr(exp.orch, 'run_orchestrator', lambda *a, **k: {'status': 'partial'})
    monkeypatch.setattr(exp.audit, 'compare', lambda *a: [])
    monkeypatch.setattr(exp, 'numerical_reference', lambda pid: {'status':'error'})
    previous = exp.orch.OUTPUT_DIR
    run = exp.run_experiment([1])
    result = json.loads((run / 'manifest.json').read_text())['episodes'][0]
    assert result['C'] == 'not_approved_or_incomplete'
    assert not result['included_in_approved_audit']
    assert exp.orch.OUTPUT_DIR == previous
    assert (run / 'manual_abc_evaluation.csv').exists()


def test_numerical_evidence_normalizes_only_unit_spelling():
    ref = {'mortality_prediction': {'probability': .2}, 'shap_explanation': {'unit': 'log_odds', 'top_features': []}, 'apache_comparison': {}}
    result = {**ref, 'shap_explanation': {'unit': 'log-odds', 'top_features': []}}
    assert exp.same_prediction_evidence(result, ref)
    result['shap_explanation']['top_features'] = [{'feature':'age'}]
    assert not exp.same_prediction_evidence(result, ref)


def test_export_review_blinds_architecture(tmp_path):
    import csv
    exp.export_review(tmp_path, [{'episode_id':1,'architecture':'A','generation_status':'success','report':{'clinical_summary':'text'}}], 42)
    report = json.loads((tmp_path / 'review_reports.json').read_text())['reports'][0]
    assert 'architecture' not in report
    assert 'generation_status' not in report
    key = list(csv.DictReader((tmp_path / 'review_key.csv').open()))[0]
    assert key['review_id'] == report['review_id'] and key['architecture'] == 'A'
    score = list(csv.DictReader((tmp_path / 'manual_abc_evaluation.csv').open()))[0]
    assert score['factual_consistency'] == '' and 'architecture' not in score


def test_paired_run_keeps_outputs_and_blinded_evidence(tmp_path, monkeypatch):
    import csv
    from copy import deepcopy
    monkeypatch.setattr(exp, 'ROOT', tmp_path)
    monkeypatch.setattr(exp.audit, 'ROOT', tmp_path)
    monkeypatch.setattr(exp.orch, 'ROOT', tmp_path)
    monkeypatch.setattr(exp.audit, '_splits', lambda: {'1': 'test'})
    severity = {'status':'success','patientunitstayid':1,'mortality_prediction':{'probability':.2},
                'shap_explanation':{'unit':'log_odds','top_features':[]},'apache_comparison':{'status':'unavailable'}}
    report = {'mortality_summary':'20.00%','clinical_summary':'Observation.','shap_summary':'SHAP log-odds.',
              'overall_explanation':'APACHE unavailable.','limitations':['Not clinically validated.']}
    output = {**severity, 'explanation':report}
    def pipeline(pid, *, max_revisions, capture_initial_explanation):
        assert capture_initial_explanation
        folder = exp.orch.patient_folder(pid)
        for name,obj in [('severity',severity),('explanation_B',output),('explanation',output)]:
            exp.orch.save_json(folder / f'{name}.json', {'patientunitstayid':pid,'result':obj})
        critic = {'patientunitstayid':pid,'status':'approved','approved':True,'issues':[]}
        history = folder / 'revision_runs' / 'run1'
        exp.orch.save_json(history / 'round_00.json', {'round':0,'critic':critic,'explanation':output})
        state = {'patientunitstayid':pid,'status':'success','severity':severity,'critic':critic,
                 'review_cycle':{'run_id':'run1','history':[{'round':0,'critic_status':'approved'}], 'revisions_used':0,
                                 'stop_reason':'approved','human_review_required':True,'history_path':str(history.relative_to(tmp_path))}}
        exp.orch.save_json(folder / 'critic.json', {'patientunitstayid':pid,'result':critic})
        exp.orch.save_json(folder / 'patient_state.json', state)
        return state
    monkeypatch.setattr(exp.orch, 'run_orchestrator', pipeline)
    def fake_single(pid, *, severity_result):
        assert severity_result == severity
        return deepcopy(output)
    monkeypatch.setattr(exp.sa, 'run_single_agent', fake_single)
    monkeypatch.setattr(exp.sa, '_payload', lambda pid, sev: ({'mock_evidence':True},sev))
    run = exp.run_experiment([1])
    record = json.loads((run / 'manifest.json').read_text())['episodes'][0]
    assert record['included_in_approved_audit']
    assert record['all_three_numerical_evidence_matches']
    assert len(list(csv.DictReader((run / 'comparison_A_B_C.csv').open()))) == 3
    assert len(list(csv.DictReader((run / 'technical_all_available.csv').open()))) == 3
    assert len(json.loads((run / 'review_reports.json').read_text())['reports']) == 3
    assert not (tmp_path / 'outputs' / 'patients').exists()


def test_baseline_runs_even_when_multi_agent_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(exp, 'ROOT', tmp_path)
    monkeypatch.setattr(exp.audit, '_splits', lambda: {'1':'test'})
    monkeypatch.setattr(exp.orch, 'run_orchestrator', lambda *a, **k: {'status':'partial'})
    ref = {'status':'success','patientunitstayid':1,'mortality_prediction':{'probability':.2}}
    monkeypatch.setattr(exp, 'numerical_reference', lambda pid: ref)
    calls = []
    def baseline(pid, *, severity_result):
        calls.append(severity_result)
        return {'status':'error','patientunitstayid':pid}
    monkeypatch.setattr(exp.sa, 'run_single_agent', baseline)
    monkeypatch.setattr(exp.sa, '_payload', lambda pid, sev: ({},sev))
    run = exp.run_experiment([1])
    assert calls == [ref]
    rec = json.loads((run/'manifest.json').read_text())['episodes'][0]
    assert rec['reference_source'] == 'deterministic_fallback'
    assert rec['A'] == 'error' and rec['C'] == 'not_approved_or_incomplete'
