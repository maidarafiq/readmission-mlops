"""API tests. The first group needs nothing; the second needs the Postgres built by
db/hospital_db_full.sql with features loaded (python -m src.load_features) and a champion
model in models/. Those tests are skipped, not failed, when either is missing."""
import json

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from src import config, db
from src.api import main as api

def live_label():
    """The version the API should report: whatever champion is in models/ (v1 on a fresh start)."""
    return config.model_label(json.loads(config.CHAMPION_META_PATH.read_text())["version"])


SRC = "pytest"          # every prediction made by these tests is tagged and removed afterwards


# ---------------------------------------------------------------- no database needed
def test_top_reasons_picks_largest_effects_and_ignores_bias():
    contrib = pd.Series({"a": 0.1, "b": -0.5, "c": 0.3, "bias": -2.0})
    x = pd.Series({"a": 1, "b": np.nan, "c": "F"})
    out = api.top_reasons(contrib, x, n=2)
    assert [r["feature"] for r in out] == ["b", "c"]
    assert out[0]["value"] is None and out[0]["impact"] == -0.5     # NaN becomes null
    assert out[1]["value"] == "F"


def test_without_a_model_the_api_reports_degraded_and_refuses_to_predict(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CHAMPION_PATH", tmp_path / "missing.joblib")
    with TestClient(api.app) as client:
        h = client.get("/health").json()
        assert h["status"] == "degraded" and h["model_loaded"] is False
        assert client.post("/predict", json={"encounter_id": "E1"}).status_code == 503
        assert client.get("/model").status_code == 503


def test_bad_input_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CHAMPION_PATH", tmp_path / "missing.joblib")
    with TestClient(api.app) as client:
        assert client.post("/predict", json={"encounter_id": 12345}).status_code == 422
        assert client.post("/predict", json={"encounter_id": "abc"}).status_code == 422
        assert client.post("/predict/batch", json={"encounter_ids": []}).status_code == 422
        assert client.post("/predict/batch", json={"encounter_ids": ["E1"] * 1001}).status_code == 422


def test_reload_is_locked_without_the_admin_key(monkeypatch):
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    with TestClient(api.app) as client:
        assert client.post("/admin/reload").status_code == 403
    monkeypatch.setenv("ADMIN_API_KEY", "k")
    with TestClient(api.app) as client:
        assert client.post("/admin/reload", headers={"X-Admin-Key": "wrong"}).status_code == 403


# ---------------------------------------------------------------- needs database + champion
@pytest.fixture
def live():
    if not config.CHAMPION_PATH.exists():
        pytest.skip("no champion model in models/ (run python -m src.train)")
    try:
        engine = db.get_engine()
        with engine.connect() as con:
            n = con.execute(sa.text("select count(*) from features.encounter_features")).scalar()
            con.execute(sa.text("select 1 from mlops.prediction_log limit 1"))
        if n == 0:
            raise RuntimeError("feature table is empty")
    except Exception as e:
        pytest.skip(f"database with loaded features not available: {type(e).__name__}")
    with TestClient(api.app) as client:
        yield client, engine
    with engine.begin() as con:
        con.execute(sa.text("delete from mlops.prediction_log where source like 'pytest%'"))


def _sample_ids(engine, n):
    with engine.connect() as con:
        return [r[0] for r in con.execute(sa.text(
            "select encounter_id from features.encounter_split where split='future_dev' "
            "order by time_rank limit :n"), {"n": n})]


def test_prediction_matches_offline_model_and_is_logged(live):
    client, engine = live
    enc = _sample_ids(engine, 1)[0]
    body = client.post("/predict", json={"encounter_id": enc, "source": SRC}).json()
    X = pd.read_parquet(config.features_path("future_dev")).loc[[enc]]
    from src.train import load_champion
    offline = float(load_champion().predict_proba(X)[:, 1][0])
    assert abs(body["readmission_probability"] - offline) < 1e-5
    assert body["risk_band"] == config.risk_band(offline)
    assert body["model_version"] == live_label() and len(body["top_reasons"]) == api.TOP_REASONS
    with engine.connect() as con:
        row = con.execute(sa.text("select risk_score, status, model_version, top_reasons "
                                  "from mlops.prediction_log where prediction_id=:i"),
                          {"i": body["prediction_id"]}).one()
    assert float(row.risk_score) == body["readmission_probability"]
    assert row.status == "ok" and row.model_version == live_label() and len(row.top_reasons) == 5


def test_unknown_encounter_gives_404_and_an_error_row(live):
    client, engine = live
    r = client.post("/predict", json={"encounter_id": "E1", "source": SRC})
    assert r.status_code == 404
    with engine.connect() as con:
        n = con.execute(sa.text("select count(*) from mlops.prediction_log "
                                "where source=:s and status='error'"), {"s": SRC}).scalar()
    assert n == 1


def test_batch_scores_all_and_uses_the_simulated_time(live, monkeypatch):
    monkeypatch.setenv("ALLOW_BACKDATING", "1")
    client, engine = live
    ids = _sample_ids(engine, 25) + ["E2"]
    r = client.post("/predict/batch", json={"encounter_ids": ids, "source": SRC + "_batch",
                                            "predicted_at": "2022-04-04T09:00:00"}).json()
    assert r["n_scored"] == 25 and r["not_found"] == ["E2"]
    with engine.connect() as con:
        ts = con.execute(sa.text("select distinct predicted_at at time zone 'UTC' from mlops.prediction_log "
                                 "where source=:s"), {"s": SRC + "_batch"}).scalars().all()
    assert [pd.Timestamp(t) for t in ts] == [pd.Timestamp("2022-04-04 09:00:00")]


def test_model_info_and_reload_with_key(live, monkeypatch):
    client, _ = live
    info = client.get("/model").json()
    assert info["model_version"] == live_label() and info["validation_metrics"]["roc_auc"] > 0.75
    monkeypatch.setenv("ADMIN_API_KEY", "k")
    assert client.post("/admin/reload", headers={"X-Admin-Key": "k"}).json()["model_version"] == live_label()
    assert client.get("/health").json()["status"] == "ok"
