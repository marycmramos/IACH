"""Synthetic end-to-end checks for the saved-results consolidation."""
import csv
import json
from pathlib import Path

import pytest
from evaluation import consolidate_offline as co


def make_run(root, name, cases, rated=False):
    folder=root/'outputs'/'abc_experiments'/name
    folder.mkdir(parents=True)
    episodes=[]; key=[]; texts=[]; scores=[]; audit=[]
    for pid,arms in cases.items():
        episodes.append({'episode_id':pid,'all_three_numerical_evidence_matches':len(arms)==3,
                         'critic_status':'needs_revision' if 'C' in arms else None,
                         'revisions_used':2 if 'C' in arms else None})
        co.write_json(folder/'review_evidence'/f'{pid}.json',{'synthetic':True})
        for arm in arms:
            rid=f'R{len(key)+1:04d}'
            key.append({'review_id':rid,'episode_id':pid,'architecture':arm,'generation_status':'success'})
            texts.append({'review_id':rid,'episode_id':pid,'report':{'clinical_summary':'Synthetic.'}})
            scores.append({'review_id':rid,'episode_id':pid,**{c:2 if rated else '' for c in co.CRITERIA},'notes':''})
            audit.append({'episode_id':pid,'architecture':arm,'numerical_evidence_matches':True,
                          **{k:True for k in ('sections_ok','mortality_ok','shap_units_ok','imputation_disclosed','apache_ok')},
                          'shap_features_mentioned':10,'shap_features_supplied':10,'technical_issue_count':0})
    co.write_json(folder/'manifest.json',{'episodes':episodes})
    co.write_json(folder/'review_reports.json',{'reports':texts})
    for filename, rows in [('review_key.csv',key),('manual_abc_evaluation.csv',scores),('technical_all_available.csv',audit)]:
        co.write_csv(folder/filename,rows,list(rows[0]))
    return folder


def test_consolidation_keeps_unapproved_and_missing_scores(tmp_path):
    make_run(tmp_path,'pilot',{1:'ABC'},rated=True)
    make_run(tmp_path,'expansion',{2:'ABC',3:'A'})
    # An earlier retry must not be pooled with the selected attempts.
    make_run(tmp_path,'retry',{2:'ABC'})
    out=tmp_path/'summary'; review=tmp_path/'review'
    result=co.consolidate(tmp_path,'pilot','expansion',out,review)
    assert result['requested_episodes']==3 and result['paired_episodes']==2
    assert result['reports']=={'A':3,'B':2,'C':2}
    assert result['paired_critic_approved']==0
    assert len(co.read_csv(out/'attempts.csv'))==3
    assert (out/'abc_pilot_qualitative.png').is_file()
    scores=co.read_csv(review/'manual_abc_evaluation.csv')
    assert len(scores)==6
    assert all(r['factual_consistency']=='' for r in scores if r['episode_id']=='2')
    scores[0]['notes']='Do not overwrite this review.'
    co.write_csv(review/'manual_abc_evaluation.csv',scores,list(scores[0]))
    co.consolidate(tmp_path,'pilot','expansion',out,review)
    assert co.read_csv(review/'manual_abc_evaluation.csv')[0]['notes']=='Do not overwrite this review.'


def test_overlapping_selected_runs_are_rejected(tmp_path):
    make_run(tmp_path,'pilot',{1:'ABC'})
    make_run(tmp_path,'expansion',{1:'ABC'})
    with pytest.raises(ValueError,match='overlap'):
        co.consolidate(tmp_path,'pilot','expansion',tmp_path/'out',tmp_path/'review')
