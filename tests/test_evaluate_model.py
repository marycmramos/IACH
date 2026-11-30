"""Offline evaluation with synthetic patients and temporary artifacts."""
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from ml_model import evaluate_model as ev, train_model as train


class SyntheticPredictor(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, xgboost__sample_weight=None):
        return self
    def predict_proba(self, X):
        p=np.where(X['age'].to_numpy()>50,0.2,0.02)
        return np.column_stack([1-p,p])


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    rows=[]
    for i in range(60):
        row={f:float(i) for f in train.FEATURES if f not in train.CATEGORICAL}
        row.update(age=60 if i%2 else 40,gender='F',unit_type='ICU',admission_source='ER',uniquepid=f'p{i}',patientunitstayid=str(i),target_icu=i%2)
        rows.append(row)
    df=pd.DataFrame(rows)
    for name,file in [('DATA','data.csv'),('MODEL','model.joblib'),('SPLIT','split.json'),('OUTPUT','out')]:
        monkeypatch.setattr(ev,name,tmp_path/file)
    monkeypatch.setattr(ev,'N_BOOTSTRAP',110)
    df.to_csv(ev.DATA,index=False)
    artifact={'mode':'24h','features':train.FEATURES,'pipeline':SyntheticPredictor()}
    joblib.dump(artifact,ev.MODEL)
    split={'train_patient_ids':df.uniquepid[:48].tolist(),'test_patient_ids':df.uniquepid[48:].tolist(),'n_train':48,'n_test':12}
    ev.SPLIT.write_text(json.dumps(split))
    return df,artifact,split


def test_load_inputs_valid(artifacts):
    a,b,p,f=ev.load_inputs()
    assert len(a)==48 and len(b)==12 and f==train.FEATURES
    assert set(a.uniquepid).isdisjoint(b.uniquepid)
    assert isinstance(p,SyntheticPredictor)


@pytest.mark.parametrize('kind',['missing','mode','features','columns','overlap','unknown_patient','count'])
def test_load_inputs_rejects_invalid_artifacts(artifacts,kind):
    df,artifact,split=artifacts
    if kind=='missing':
        ev.MODEL.unlink()
        with pytest.raises(FileNotFoundError): ev.load_inputs()
        return
    if kind=='mode': artifact['mode']='48h'
    elif kind=='features': artifact['features']=artifact['features'][:-1]
    elif kind=='columns': df=df.drop(columns=['age'])
    elif kind=='overlap': split['test_patient_ids'].append(split['train_patient_ids'][0])
    elif kind=='unknown_patient': split['test_patient_ids'][0]='unknown'
    else: split['n_test']+=1
    joblib.dump(artifact,ev.MODEL); df.to_csv(ev.DATA,index=False); ev.SPLIT.write_text(json.dumps(split))
    with pytest.raises(ValueError): ev.load_inputs()


def test_metrics_and_threshold_known_values():
    result=ev.metrics([0,1],[0.2,0.8])
    assert result['roc_auc']==result['pr_auc']==1
    assert result['brier']==pytest.approx(.04)
    m=ev.threshold_metrics([0,0,1,1],[.1,.8,.2,.9],.5)
    assert (m['tn'],m['fp'],m['fn'],m['tp'])==(1,1,1,1)
    assert m['f1_score']==m['sensitivity']==m['specificity']==.5
    assert ev.threshold_metrics([0,1],[.1,.2],.9)['precision']==0
    assert ev.threshold_metrics([0,0],[.1,.2],.9)['recall']==0
    assert ev.threshold_metrics([1,1],[.1,.2],.9)['specificity']==0


def test_bootstrap_bounds_and_insufficient_samples(artifacts,monkeypatch):
    _,test,p,f=ev.load_inputs(); test['probability']=p.predict_proba(test[f])[:,1]
    result=ev.bootstrap(test)
    assert set(result)=={'roc_auc','pr_auc','brier'}
    assert all(0<=v['lower_95']<=v['upper_95']<=1 for v in result.values())
    monkeypatch.setattr(ev,'N_BOOTSTRAP',5)
    with pytest.raises(ValueError): ev.bootstrap(test)


def test_threshold_selection_and_unreachable_target(artifacts,monkeypatch):
    a,_,p,f=ev.load_inputs()
    threshold,grid,_=ev.threshold_cv(a,p,f)
    assert threshold is not None
    eligible=grid[grid.sensitivity>=ev.MIN_SENSITIVITY]
    expected=eligible.sort_values(['specificity','precision','threshold'],ascending=False).iloc[0].threshold
    assert threshold==expected
    monkeypatch.setattr(ev,'THRESHOLDS',np.array([.95]))
    threshold,_,_=ev.threshold_cv(a,p,f)
    assert threshold is None


def test_evaluation_main_artifacts(artifacts):
    ev.main()
    result=json.loads((ev.OUTPUT/'evaluation_24h.json').read_text(encoding='utf-8'))
    assert result['metrics']['n']==12 and result['metrics']['deaths']==6
    assert result['threshold_experiment']['chosen_on_training_oof'] is not None
    for name in ['calibration_24h.png','probability_distribution_24h.png','calibration_bins_24h.csv','threshold_grid_24h.csv']:
        assert (ev.OUTPUT/name).stat().st_size>0
    bins=pd.read_csv(ev.OUTPUT/'calibration_bins_24h.csv')
    assert bins.n.sum()==12
