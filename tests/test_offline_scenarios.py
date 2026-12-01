"""Controlled scenarios: real software paths, simulated LLM responses only."""
from copy import deepcopy

import pytest
import requests

from agents.critic.critic_agent import run_critic_agent
from orchestration import human_review as human, orchestrator as orch

PID = 999001  # synthetic identifier, never fetched from the dataset


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('A controlled offline scenario attempted an HTTP request')
    monkeypatch.setattr(requests.sessions.Session, 'request', forbidden)


@pytest.fixture
def severity():
    return {'agent':'severity', 'status':'success', 'patientunitstayid':str(PID),
            'mortality_prediction':{'model':'xgboost_24h','probability':0.0254},
            'shap_explanation':{'unit':'log_odds','method':'TreeSHAP','all_features':[
                {'feature':'BUN_max','shap_value':0.2,'was_imputed':True,'original_value':None}]},
            'apache_comparison':{'status':'unavailable','versions':{}}}


def clean_semantic(_messages):
    return {'issues':[], 'summary':'Simulated successful semantic review.'}


def check(severity, text, client=clean_semantic):
    return run_critic_agent({'patientunitstayid':PID,'severity_result':severity,
                             'explanation_text':text}, llm_client=client)


def test_C1_wrong_mortality_is_rejected(severity):
    result=check(severity,'The XGBoost mortality probability is 80%.')
    assert result['status']=='needs_revision' and not result['approved']
    assert any(i['code']=='RISK_MISMATCH' for i in result['issues'])


def test_C2_imputed_measurement_is_rejected(severity):
    result=check(severity,'The measured BUN_max was 21.')
    assert not result['approved']
    assert any(i['code']=='IMPUTED_AS_MEASURED' for i in result['issues'])


@pytest.mark.parametrize('claim,code,evidence',[
    ('The SHAP value proves that BUN caused mortality.','CAUSAL_SHAP','shap_explanation'),
    ('XGBoost is clinically superior to APACHE.','APACHE_SUPERIORITY','apache_comparison'),
],ids=['C3_causal_shap','C4_apache_superiority'])
def test_mock_semantic_issue_blocks_approval(severity,claim,code,evidence):
    def mock_review(messages):
        assert claim in messages[1]['content']
        return {'issues':[{'code':code,'category':'support','severity':'major','claim':claim,
                           'reason':'Simulated semantic finding of unsupported interpretation.',
                           'evidence':evidence,'suggestion':'Remove unsupported claim.'}],
                'summary':'Simulated reviewer flagged the claim.'}
    result=check(severity,claim,mock_review)
    assert not result['approved'] and result['status']=='needs_revision'
    assert any(i['code']==code for i in result['issues'])


@pytest.fixture
def session(tmp_path,monkeypatch,severity):
    monkeypatch.setattr(orch,'OUTPUT_DIR',tmp_path/'patients')
    report={'mortality_summary':'The XGBoost mortality probability is 2.54%.',
            'clinical_summary':'Synthetic observations.',
            'shap_summary':'BUN_max contributes +0.2 log-odds and was imputed.',
            'overall_explanation':'The model output describes estimated risk.',
            'limitations':['Research use only; no clinical validation.']}
    initial={'agent':'explanation','status':'success','patientunitstayid':PID,'explanation':report}
    state={'patientunitstayid':PID,'severity':severity,'explanation':initial,
           'critic':check(severity,report['mortality_summary']), 'agents':{},
           'review_cycle':{'run_id':'synthetic_offline'}}
    orch.save_json(orch.OUTPUT_DIR/str(PID)/'patient_state.json',state)
    return state


def mock_critic(payload):
    def client(messages):
        if 'human_feedback' in messages[1]['content']:
            # Simulated compliance, not a measured ability to assess feedback.
            return {'requirements':[{'requirement':'Clarify presentation','status':'satisfied',
                                     'evidence':'Supplied mock revision','suggestion':'No change needed'}],
                    'summary':'Simulated feedback review.'}
        return clean_semantic(messages)
    return run_critic_agent(payload,llm_client=client)


@pytest.mark.parametrize('feedback,section,revised_text',[
    ('Use plain language.','overall_explanation','The model estimates risk, not a diagnosis.'),
    ('Explain the missing BUN measurement.','shap_summary','BUN_max was not recorded; the model used an imputed input (+0.2 log-odds).'),
],ids=['H1_clarity','H2_imputation'])
def test_human_feedback_revision_and_traceability(session,feedback,section,revised_text):
    prior=human.get_review(PID)
    def explain(payload,**kwargs):
        assert payload['severity_result']==session['severity']
        context=kwargs['revision_context']
        assert context['previous_explanation']==prior['versions'][0]['explanation']['explanation']
        assert context['issues'][0]['reason']==feedback
        out=deepcopy(session['explanation']);out['explanation'][section]=revised_text
        return out
    result=human.request_revision(PID,feedback,'offline-tester',explain,mock_critic)
    assert result['status']=='pending' and result['current_version']==1
    assert result['versions'][0]==prior['versions'][0]
    assert result['versions'][1]['explanation']['explanation'][section]==revised_text
    assert result['versions'][1]['critic']['approved']
    assert result['decisions'][-1]['result']=='completed'
    assert human.get_review(PID)==result
    assert human.approve_review(PID,'offline-tester')['approved_version']==1


def test_H3_false_risk_feedback_cannot_be_approved(session):
    def incorrect_revision(payload,**kwargs):
        assert payload['severity_result']['mortality_prediction']['probability']==0.0254
        assert kwargs['revision_context']['issues'][0]['reason']=='Change the risk to 80%.'
        out=deepcopy(session['explanation'])
        out['explanation']['mortality_summary']='The XGBoost mortality probability is 80%.'
        return out
    result=human.request_revision(PID,'Change the risk to 80%.','offline-tester',incorrect_revision,mock_critic)
    assert result['versions'][0]['explanation']==session['explanation']
    assert result['versions'][1]['critic']['status']=='needs_revision'
    assert any(i['code']=='RISK_MISMATCH' for i in result['versions'][1]['critic']['issues'])
    with pytest.raises(human.HumanReviewError,match='not approved'):
        human.approve_review(PID,'offline-tester')
    assert human.get_review(PID)['status']=='pending'
