"""Patient-level splitting, preprocessing and miniature real XGBoost training."""
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from ml_model import train_model as train


@pytest.fixture
def synthetic_dataset(tmp_path, monkeypatch):
    rows=[]
    for i in range(60):
        for j in range(1+i%3):
            row={f:float(i%2*20+i%5+j) for f in train.FEATURES if f not in train.CATEGORICAL}
            row.update(gender='F' if i%2 else 'M',unit_type='ICU',admission_source='ER',uniquepid=f'p{i:03}',patientunitstayid=f'{i:03}{j}',target_icu=i%2)
            rows.append(row)
    df=pd.DataFrame(rows)
    path=tmp_path/'features.csv'; df.to_csv(path,index=False)
    monkeypatch.setattr(train,'INPUT',path)
    monkeypatch.setattr(train,'MODEL',tmp_path/'models'/'model.joblib')
    monkeypatch.setattr(train,'RESULTS',tmp_path/'results')
    monkeypatch.setattr(train,'PARAMS',{**train.PARAMS,'n_estimators':5})
    return df,path


def test_load_cleaning(synthetic_dataset):
    df,path=synthetic_dataset
    df.loc[0,'age']=np.inf; df.loc[1,'gender']=' '; df.to_csv(path,index=False)
    loaded=train.load_data()
    assert pd.isna(loaded.loc[0,'age']) and pd.isna(loaded.loc[1,'gender'])
    assert loaded[train.TARGET].isin([0,1]).all()


@pytest.mark.parametrize('kind',['missing_file','extra_column','missing_id','duplicate','invalid_target'])
def test_load_rejects_invalid_data(synthetic_dataset,kind):
    df,path=synthetic_dataset
    if kind=='missing_file':
        path.unlink()
        with pytest.raises(FileNotFoundError): train.load_data()
        return
    if kind=='extra_column': df['leak']=1
    elif kind=='missing_id': df.loc[0,'uniquepid']=None
    elif kind=='duplicate': df.loc[1,'patientunitstayid']=df.loc[0,'patientunitstayid']
    else: df.loc[0,train.TARGET]=2
    df.to_csv(path,index=False)
    with pytest.raises(ValueError): train.load_data()


def test_group_split_and_folds(synthetic_dataset):
    df,_=synthetic_dataset
    a,b,_=train.split_data(df)
    assert set(a.uniquepid).isdisjoint(b.uniquepid)
    assert set(a.uniquepid)|set(b.uniquepid)==set(df.uniquepid)
    seen=[]
    for tr,va in train.patient_folds(a):
        assert set(tr.uniquepid).isdisjoint(va.uniquepid)
        assert tr[train.TARGET].nunique()==va[train.TARGET].nunique()==2
        seen.extend(va.patientunitstayid)
    assert sorted(seen)==sorted(a.patientunitstayid)


def test_split_rejects_single_class(synthetic_dataset):
    df,_=synthetic_dataset; df[train.TARGET]=0
    with pytest.raises(ValueError): train.split_data(df)


def test_patient_weights(synthetic_dataset):
    df,_=synthetic_dataset
    w=train.patient_weights(df)
    totals=df.assign(weight=w).groupby('uniquepid').weight.sum()
    assert w.mean()==pytest.approx(1)
    assert np.allclose(totals,totals.iloc[0])


def test_score_known_values():
    result=train.score([0,1],[0.2,0.8])
    assert result['roc_auc']==result['pr_auc']==1
    assert result['brier']==pytest.approx(0.04)


def test_training_main_persists_real_pipeline(synthetic_dataset):
    train.main()
    artifact=joblib.load(train.MODEL)
    split=json.loads((train.RESULTS/'split_24h.json').read_text())
    report=json.loads((train.RESULTS/'training_24h.json').read_text())
    assert artifact['mode']=='24h' and artifact['features']==train.FEATURES
    assert set(split['train_patient_ids']).isdisjoint(split['test_patient_ids'])
    assert len(report['cv_folds'])==3 and report['test']['n']==split['n_test']
    df=train.load_data(); sample=df[train.FEATURES].iloc[:2].copy()
    sample.loc[sample.index[0],'gender']='unseen'; sample.loc[sample.index[0],'age']=np.nan
    probabilities=artifact['pipeline'].predict_proba(sample)
    assert probabilities.shape==(2,2) and np.allclose(probabilities.sum(axis=1),1)
