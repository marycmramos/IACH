"""Synthetic CSV tests; all writes are confined to pytest temporary directories."""
import pandas as pd
import pytest
from ml_model import prepare_data as prep


def test_read_csv_strips_columns(tmp_path):
    path = tmp_path / 'input.csv'
    path.write_text(' id ,value\n1,2\n')
    assert prep.read_csv(path, ['id']).iloc[0]['id'] == 1
    with pytest.raises(ValueError):
        prep.read_csv(path, ['missing'])
    with pytest.raises(FileNotFoundError):
        prep.read_csv(tmp_path/'absent.csv', [])


def test_patient_file_discovery(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, 'DATA_DIR', tmp_path)
    with pytest.raises(FileNotFoundError):
        prep.find_patient_file()
    nested = tmp_path/'nested'; nested.mkdir()
    path = nested/'patient.csv'; path.touch()
    assert prep.find_patient_file() == path
    other = tmp_path/'other'; other.mkdir(); (other/'patient.csv').touch()
    with pytest.raises(ValueError):
        prep.find_patient_file()
    direct = tmp_path/'patient.csv'; direct.touch()
    assert prep.find_patient_file() == direct


def test_vital_window_and_time_order():
    df = pd.DataFrame({'patientunitstayid':[1]*5,'observationoffset':[1440,-1,0,1441,20],'heartrate':[90,999,60,999,75]})
    row = prep.aggregate_vitals(df, {'heartrate':'hr'},1440).iloc[0]
    assert list(row[['hr_mean','hr_min','hr_max','hr_last']]) == [75,60,90,90]


def test_lab_window_names_and_empty():
    df = pd.DataFrame({'patientunitstayid':[1]*6,'labresultoffset':[1440,-1,0,1441,20,20],'labname':['BUN']*5+['unknown'],'labresult':[30,999,10,999,20,999]})
    row = prep.aggregate_labs(df,1440).iloc[0]
    assert list(row[['BUN_first','BUN_mean','BUN_min','BUN_max','BUN_last']]) == [10,20,10,30,30]
    empty = prep.aggregate_labs(df.iloc[:0],1440)
    assert empty.empty and set(prep.LAB_FEATURES).issubset(empty.columns)


@pytest.fixture
def csv_inputs(tmp_path, monkeypatch):
    data = tmp_path/'data'; data.mkdir()
    processed = tmp_path/'processed'; processed.mkdir()
    output = tmp_path/'out'/'features.csv'
    for key,value in [('DATA_DIR',data),('PROCESSED_DIR',processed),('OUTPUT_FILE',output)]:
        monkeypatch.setattr(prep,key,value)
    patients = pd.DataFrame({'patientunitstayid':[1,2,3,4,5,6], 'uniquepid':['a','a','b','c','d','e'], 'unitdischargestatus':[' Alive ','Expired','Alive','Unknown','Alive','Alive'], 'unitdischargeoffset':[1500,2000,1440,2000,1439,'bad']})
    patients.to_csv(data/'patient.csv',index=False)
    pd.DataFrame({'patientunitstayid':[1,2],'age':[60,'bad'],'gender':['F','M'],'unit_type':['ICU','ICU'],'admission_source':['ER','ER']}).to_csv(processed/'clinical_agent_data.csv',index=False)
    for name, signals in [('vitalPeriodic_agent_raw.csv',prep.PERIODIC_SIGNALS),('vitalAperiodic_agent_raw.csv',prep.APERIODIC_SIGNALS)]:
        pd.DataFrame({'patientunitstayid':[1,1,1],'observationoffset':[0,1440,1441],**{s:[10,20,999] for s in signals}}).to_csv(processed/name,index=False)
    pd.DataFrame({'patientunitstayid':[1,1],'labresultoffset':[0,1441],'labname':['BUN','BUN'],'labresult':[15,999]}).to_csv(processed/'lab_agent_raw.csv',index=False)
    return patients,data,processed,output


def test_prepare_main_eligibility_and_schema(csv_inputs):
    _,_,_,output = csv_inputs
    prep.main()
    df = pd.read_csv(output)
    assert list(df.patientunitstayid) == [1,2]
    assert list(df.target_icu) == [0,1]
    assert list(df.columns) == ['patientunitstayid','uniquepid','target_icu',*prep.FEATURES]
    assert len(prep.FEATURES) == 53
    assert df.loc[0,'hr_last'] == 20 and df.loc[0,'BUN_last'] == 15
    assert pd.isna(df.loc[1,'hr_last']) and pd.isna(df.loc[0,'glucose_last'])


@pytest.mark.parametrize('kind',['duplicate_patient','duplicate_clinical','no_eligible'])
def test_prepare_rejects_bad_data(csv_inputs,kind):
    patients,data,processed,_ = csv_inputs
    if kind == 'duplicate_patient':
        pd.concat([patients,patients.iloc[:1]]).to_csv(data/'patient.csv',index=False)
    elif kind == 'duplicate_clinical':
        path = processed/'clinical_agent_data.csv'; df=pd.read_csv(path)
        pd.concat([df,df.iloc[:1]]).to_csv(path,index=False)
    else:
        patients['unitdischargeoffset']=0; patients.to_csv(data/'patient.csv',index=False)
    with pytest.raises(ValueError):
        prep.main()
