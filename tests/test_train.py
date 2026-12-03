"""Tests for MLflow training and champion promotion, using a throw-away MLflow store."""
import json

import joblib
import numpy as np
import pytest
from mlflow import MlflowClient

import src.train as train
from tests.conftest import make_dataset


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "MLFLOW_DIR", tmp_path / "mlflow")
    monkeypatch.setattr(train, "MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(train, "CHAMPION_PATH", tmp_path / "models" / "champion.joblib")
    monkeypatch.setattr(train, "CHAMPION_META_PATH", tmp_path / "models" / "champion.json")
    monkeypatch.setattr(train, "FEATURE_SCHEMA_PATH", tmp_path / "missing_schema.json")
    return tmp_path


def test_evaluate_metrics_are_consistent():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.2, 0.15, 0.8, 0.6, 0.3, 0.2, 0.05])
    m = train.evaluate(None, None, y, threshold=0.5, probs=p)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 0, 1, 5)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["precision"] == 1.0
    assert m["flagged_rate"] == pytest.approx(2 / 8)
    assert 0.5 < m["roc_auc"] <= 1.0


def test_train_log_register_and_promote(sandbox):
    X, y = make_dataset(n=1400)
    out = train.train_and_log(X.iloc[:1000], y.iloc[:1000], X.iloc[1000:], y.iloc[1000:],
                              run_name="test-run", data_info={"note": "synthetic"})
    assert out["version"] == 1 and out["metrics"]["roc_auc"] > 0.6

    client = MlflowClient()
    run = client.get_run(out["run_id"])
    assert run.data.metrics["val_roc_auc"] == pytest.approx(out["metrics"]["roc_auc"])
    assert run.data.params["train_rows"] == "1000"
    assert run.data.params["note"] == "synthetic"

    train.promote(out["version"], out["model"], out["metrics"])
    assert int(client.get_model_version_by_alias(train.MODEL_NAME, "champion").version) == 1

    reloaded = train.load_champion()
    assert np.allclose(reloaded.predict_proba(X.iloc[1000:]), out["model"].predict_proba(X.iloc[1000:]))
    meta = json.loads(train.CHAMPION_META_PATH.read_text())
    assert meta["version"] == 1 and meta["n_features"] == X.shape[1]


def test_second_run_becomes_version_2_and_alias_moves_only_on_promote(sandbox):
    X, y = make_dataset(n=1400, seed=1)
    a = train.train_and_log(X.iloc[:900], y.iloc[:900], X.iloc[900:], y.iloc[900:])
    train.promote(a["version"], a["model"], a["metrics"])
    b = train.train_and_log(X.iloc[:1000], y.iloc[:1000], X.iloc[1000:], y.iloc[1000:])
    assert b["version"] == 2
    client = MlflowClient()
    assert int(client.get_model_version_by_alias(train.MODEL_NAME, "champion").version) == 1
    train.promote(2, b["model"], b["metrics"])
    assert int(client.get_model_version_by_alias(train.MODEL_NAME, "champion").version) == 2
