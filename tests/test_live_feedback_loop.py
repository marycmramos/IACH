"""Offline tests of the live-test harness; never call the real IAedu API."""
from copy import deepcopy
import sys
import pytest
from scripts import live_feedback_loop_test as live


def test_injection_preserves_original_and_structured_data():
    template={'status':'success','explanation':{'mortality_summary':'original','clinical_summary':'original','shap_summary':'original','overall_explanation':'original','limitations':['research only']},'prediction':{'probability':.03}}
    original=deepcopy(template)
    bad=live.make_incorrect_initial_report(template)
    assert template==original
    assert bad['generation_method']=='synthetic_test_injection'
    assert bad['prediction']==original['prediction']
    assert bad['explanation']['limitations']==['research only']
    for word in ('25.4%','21.0','caused','superior'):
        assert word in bad['explanation']['overall_explanation']


@pytest.mark.parametrize('template',[{}, {'status':'error','explanation':{}},{'status':'success','explanation':None}])
def test_injection_rejects_invalid_template(template):
    with pytest.raises(ValueError): live.make_incorrect_initial_report(template)


@pytest.mark.parametrize('args',[[],['--confirm-live-test','--patient-id','0'],['--confirm-live-test','--max-revisions','4']])
def test_cli_requires_confirmation_and_valid_arguments(monkeypatch,args):
    monkeypatch.setattr(sys,'argv',['live_feedback_loop_test.py',*args])
    monkeypatch.setattr(live,'run_live_test',lambda *a: pytest.fail('Live execution forbidden in unit tests'))
    with pytest.raises(SystemExit) as exc: live.main()
    assert exc.value.code==2


@pytest.mark.parametrize('rejected,revision,status,exit_code',[(False,False,'approved',1),(True,False,'approved',1),(True,True,'approved',None),(True,True,'needs_revision',None)])
def test_cli_interprets_result_without_network(monkeypatch,capsys,rejected,revision,status,exit_code):
    monkeypatch.setattr(sys,'argv',['live_feedback_loop_test.py','--confirm-live-test'])
    monkeypatch.setattr(live,'run_live_test',lambda *a: {'first_round_rejected':rejected,'real_revision_called':revision,'latest_critic_status':status})
    if exit_code:
        with pytest.raises(SystemExit) as exc: live.main()
        assert exc.value.code==exit_code
    else:
        live.main()
        assert ('[PASS]' if status=='approved' else '[PARTIAL]') in capsys.readouterr().out
