"""Phase 0 smoke tests: prove the project imports and CI runs."""
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import DROP_COLS, risk_band

client = TestClient(app)


def test_health_answers():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] in ("ok", "degraded")


def test_predict_rejects_bad_input():
    r = client.post("/predict", json={"encounter_id": 12345})
    assert r.status_code == 422


def test_risk_bands():
    assert risk_band(0.05) == "low"
    assert risk_band(0.15) == "medium"
    assert risk_band(0.40) == "high"


def test_leakage_columns_excluded():
    assert {"patient_id", "attending_id", "discharge_dt", "zip3"} <= set(DROP_COLS)
