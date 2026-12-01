import csv
import json
import pytest
from evaluation import run_abc, score_abc


def setup_scores(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps({'episodes':[{'episode_id':1}]}))
    run_abc.export_review(tmp_path, [{'episode_id':1,'architecture':arm,'generation_status':'success','report':{}} for arm in 'ABC'],42)
    path = tmp_path/'manual_abc_evaluation.csv'
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return path,rows


def save(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def test_blank_ratings_are_not_zero(tmp_path):
    setup_scores(tmp_path)
    result=score_abc.summarize(tmp_path)
    assert result['arms']['A']['mean_total_out_of_10'] is None
    assert result['fully_rated_paired_episodes']==0


def test_complete_ratings_are_paired(tmp_path):
    path,rows=setup_scores(tmp_path)
    for row in rows:
        for c in score_abc.CRITERIA: row[c]='2'
    save(path,rows)
    result=score_abc.summarize(tmp_path)
    assert result['fully_rated_paired_episodes']==1
    assert result['paired_mean_total_out_of_10']=={'A':10,'B':10,'C':10}


def test_invalid_rating_rejected(tmp_path):
    path,rows=setup_scores(tmp_path)
    rows[0]['clarity']='3';save(path,rows)
    with pytest.raises(ValueError,match='Invalid rating'):
        score_abc.summarize(tmp_path)
