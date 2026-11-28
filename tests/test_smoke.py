"""Phase 0 smoke tests: prove the project imports and CI runs."""
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import DROP_COLS, risk_band

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_contract_shape():
    r = client.post("/predict", json={"encounter_id": 1})
    assert r.status_code == 200
    body = r.json()
    for key in ["encounter_id", "readmission_probability", "risk_band", "model_version", "latency_ms"]:
        assert key in body
    assert 0.0 <= body["readmission_probability"] <= 1.0


def test_predict_rejects_bad_input():
    r = client.post("/predict", json={"encounter_id": "abc"})
    assert r.status_code == 422


def test_risk_bands():
    assert risk_band(0.05) == "low"
    assert risk_band(0.15) == "medium"
    assert risk_band(0.40) == "high"


def test_leakage_columns_excluded():
    assert {"patient_id", "attending_id", "discharge_dt", "zip3"} <= set(DROP_COLS)
