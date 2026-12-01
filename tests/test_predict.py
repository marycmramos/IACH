"""Offline tests of the 24-hour inference contract and TreeSHAP."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from ml_model import predict as p


FEATURES = ['age', *p.CATEGORICAL, *[f'numeric_{i}' for i in range(49)]]


@pytest.fixture
def values():
    return {**{name: 1.0 for name in FEATURES},
            'age': 65, 'gender': 'Female', 'unit_type': 'ICU',
            'admission_source': 'ED'}


@pytest.fixture(autouse=True)
def clear_cache():
    p.load_model.cache_clear()
    yield
    p.load_model.cache_clear()


@pytest.fixture
def artifact(tmp_path, monkeypatch):
    path = tmp_path / 'model.joblib'
    path.touch()
    monkeypatch.setattr(p, 'MODEL_PATH', path)
    data = {'mode': '24h', 'pipeline': object(), 'features': FEATURES.copy()}
    loader = Mock(return_value=data)
    monkeypatch.setattr(p.joblib, 'load', loader)
    return data, loader


def test_model_loading_and_cache(artifact):
    data, loader = artifact
    assert p.load_model() == (data['pipeline'], FEATURES)
    assert p.load_model() == (data['pipeline'], FEATURES)
    loader.assert_called_once_with(p.MODEL_PATH)


def test_missing_model(tmp_path, monkeypatch):
    monkeypatch.setattr(p, 'MODEL_PATH', tmp_path / 'absent.joblib')
    with pytest.raises(FileNotFoundError):
        p.load_model()


@pytest.mark.parametrize('change, message', [
    ({'mode': '48h'}, '24h'),
    ({'features': FEATURES[:-1]}, 'Lista de features'),
    ({'features': FEATURES[:-1] + ['age']}, 'Lista de features'),
    ({'features': FEATURES[:-1] + ['prediction_hour']}, 'prediction_hour'),
    ({'features': ['age', 'unit_type', 'admission_source', 'other', *FEATURES[4:]]}, 'categóricas'),
])
def test_invalid_artifact(artifact, change, message):
    data, _ = artifact
    data.update(change)
    with pytest.raises(ValueError, match=message):
        p.load_model()


def test_invalid_artifact_type(artifact):
    _, loader = artifact
    loader.return_value = []
    with pytest.raises(ValueError, match='Formato'):
        p.load_model()


def test_prepare_order_and_conversion(values):
    values.update(age='65.5', gender=' Female ')
    X, missing = p.prepare_features(dict(reversed(list(values.items()))), FEATURES)
    assert list(X.columns) == FEATURES
    assert X.shape == (1, 53)
    assert X.iloc[0]['age'] == 65.5
    assert X.iloc[0]['gender'] == 'Female'
    assert missing == []


def test_missing_values(values):
    values.update(age=None, gender='  ', unit_type=np.nan, numeric_0=np.nan)
    X, missing = p.prepare_features(values, FEATURES)
    assert set(missing) == {'age', 'gender', 'unit_type', 'numeric_0'}
    assert X[missing].isna().all().all()


@pytest.mark.parametrize('key, value, message', [
    ('age', True, 'booleano'), ('age', 'bad', 'numérico inválido'),
    ('age', [], 'numérico inválido'), ('age', np.inf, 'não finito'),
    ('age', '-inf', 'não finito'), ('gender', 42, 'string'),
])
def test_invalid_feature_values(values, key, value, message):
    values[key] = value
    with pytest.raises(ValueError, match=message):
        p.prepare_features(values, FEATURES)


def test_non_dict():
    with pytest.raises(TypeError):
        p.prepare_features([], FEATURES)


def test_missing_key(values):
    del values['age']
    with pytest.raises(ValueError, match='obrigatórias'):
        p.prepare_features(values, FEATURES)


@pytest.mark.parametrize('key', ['target', 'patientunitstayid', 'apache', 'prediction_hour'])
def test_unexpected_keys(values, key):
    values[key] = 1
    with pytest.raises(ValueError, match='desconhecidas'):
        p.prepare_features(values, FEATURES)


@pytest.mark.parametrize('name, expected', [
    ('numeric__age', 'age'), ('num__age', 'age'),
    ('categorical__admission_source_ED', 'admission_source'),
    ('cat__unit_type_ICU', 'unit_type'), ('cat__gender_Female', 'gender'),
])
def test_original_feature_mapping(name, expected):
    assert p.original_feature_name(name) == expected


def test_unknown_transformed_name():
    with pytest.raises(ValueError, match='desconhecida'):
        p.original_feature_name('other__age')


@pytest.fixture(scope='module')
def fitted_pipeline():
    # Deliberately small synthetic training set, independent of the ICU dataset.
    rng = np.random.default_rng(42)
    numeric = [f for f in FEATURES if f not in p.CATEGORICAL]
    X = pd.DataFrame(rng.normal(size=(64, len(numeric))), columns=numeric)
    X['age'] = np.arange(64) + 20
    X['gender'] = ['Female', 'Male'] * 32
    X['unit_type'] = ['ICU', 'Other'] * 32
    X['admission_source'] = ['ED', 'Ward'] * 32
    X.loc[0, 'numeric_0'] = np.nan
    y = (X['age'] >= 52).astype(int)
    preprocess = ColumnTransformer([
        ('numeric', SimpleImputer(strategy='median'), numeric),
        ('categorical', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(handle_unknown='ignore')),
        ]), list(p.CATEGORICAL)),
    ])
    pipeline = Pipeline([('preprocess', preprocess), ('xgboost', XGBClassifier(
        n_estimators=8, max_depth=2, learning_rate=.3, n_jobs=1, random_state=42))])
    return pipeline.fit(X[FEATURES], y)


def test_real_prediction_and_shap(fitted_pipeline, values, monkeypatch):
    monkeypatch.setattr(p, 'load_model', lambda: (fitted_pipeline, FEATURES))
    values.update(numeric_0=None, gender=None)
    result = p.predict_mortality(values)
    X, _ = p.prepare_features(values, FEATURES)
    assert result['mortality_probability'] == pytest.approx(fitted_pipeline.predict_proba(X)[0, 1])
    assert result['prediction_hour'] == 24
    assert result['outcome'] == 'icu_mortality_after_24h'
    assert result['shap_unit'] == 'log_odds'
    assert result['n_features'] == 53
    assert result['n_missing_features'] == 2
    assert set(result['missing_features']) == {'numeric_0', 'gender'}
    rows = result['shap_values']
    assert len(rows) == 53
    assert {r['feature'] for r in rows} == set(FEATURES)
    assert result['top_shap_features'] == rows[:10]
    assert [abs(r['shap_value']) for r in rows] == sorted((abs(r['shap_value']) for r in rows), reverse=True)
    by_name = {r['feature']: r for r in rows}
    assert by_name['numeric_0']['original_value'] is None
    assert by_name['numeric_0']['was_imputed'] is True
    assert np.isfinite(by_name['numeric_0']['processed_value'])
    assert by_name['gender']['was_imputed'] is True
    assert by_name['gender']['processed_value'] is None
    assert by_name['age']['original_value'] == 65
    assert 0 < result['base_probability'] < 1
    base = np.log(result['base_probability'] / (1-result['base_probability']))
    assert expit(base + sum(r['shap_value'] for r in rows)) == pytest.approx(result['mortality_probability'], abs=1e-5)
    for r in rows:
        assert r['direction'] == ('aumenta' if r['shap_value'] > 0 else 'diminui' if r['shap_value'] < 0 else 'neutro')


def test_reconstruction_failure(fitted_pipeline, values, monkeypatch):
    monkeypatch.setattr(p, 'load_model', lambda: (fitted_pipeline, FEATURES))
    monkeypatch.setattr(p, 'explain_prediction', lambda *args: {'reconstructed_probability': -1})
    with pytest.raises(ValueError, match='não reproduzem'):
        p.predict_mortality(values)


def test_multiple_rows_rejected(fitted_pipeline, values):
    X, missing = p.prepare_features(values, FEATURES)
    with pytest.raises(ValueError, match='única avaliação'):
        p.explain_prediction(fitted_pipeline, pd.concat([X, X]), FEATURES, missing)


def test_invalid_contribution_shape(fitted_pipeline, values, monkeypatch):
    X, missing = p.prepare_features(values, FEATURES)
    model = fitted_pipeline.named_steps['xgboost']
    monkeypatch.setattr(model, 'get_booster', lambda: SimpleNamespace(predict=lambda *a, **k: np.zeros((1, 2))))
    with pytest.raises(ValueError, match='Dimensão inesperada'):
        p.explain_prediction(fitted_pipeline, X, FEATURES, missing)


def test_unexpected_original_feature(fitted_pipeline, values):
    X, missing = p.prepare_features(values, FEATURES)
    with pytest.raises(ValueError, match='Feature inesperada'):
        p.explain_prediction(fitted_pipeline, X, FEATURES[:-1], missing)


def test_missing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(p, 'DATA_PATH', tmp_path / 'missing.csv')
    with pytest.raises(FileNotFoundError):
        p.test_with_episode('1')


@pytest.mark.parametrize('ids', [['2'], ['1', '1']])
def test_invalid_episode_selection(tmp_path, monkeypatch, ids):
    path = tmp_path / 'data.csv'
    pd.DataFrame({'patientunitstayid': ids, 'uniquepid': ['p']*len(ids)}).to_csv(path, index=False)
    monkeypatch.setattr(p, 'DATA_PATH', path)
    with pytest.raises(ValueError, match='Episódio não encontrado'):
        p.test_with_episode('1')


def test_episode_demo(tmp_path, monkeypatch, fitted_pipeline, values, capsys):
    path = tmp_path / 'data.csv'
    values['age'] = None
    pd.DataFrame([{**values, 'patientunitstayid': '1', 'uniquepid': 'p'}]).to_csv(path, index=False)
    monkeypatch.setattr(p, 'DATA_PATH', path)
    monkeypatch.setattr(p, 'load_model', lambda: (fitted_pipeline, FEATURES))
    result = p.test_with_episode('1')
    assert result['n_missing_features'] == 1
    assert 'Probabilidade de mortalidade:' in capsys.readouterr().out
