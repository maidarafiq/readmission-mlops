"""Readmission risk API. Owner: Person 3.

Phase 0 version: /health works and /predict returns a placeholder, so the
dashboard and tests can be built before the real model exists. Replace with
the full version from the implementation guide, Person 3, Step 2.
"""
import json

from fastapi import FastAPI
from pydantic import BaseModel

from src.config import CHAMPION_META_PATH, risk_band

app = FastAPI(title="Readmission Risk API")


def model_version() -> str:
    if CHAMPION_META_PATH.exists():
        return str(json.loads(CHAMPION_META_PATH.read_text())["version"])
    return "none"


class PredictRequest(BaseModel):
    encounter_id: int


@app.get("/health")
def health():
    return {"status": "ok", "model_version": model_version()}


@app.post("/predict")
def predict(req: PredictRequest):
    p = 0.10  # placeholder until Person 2's model is saved
    return {
        "encounter_id": req.encounter_id,
        "readmission_probability": p,
        "risk_band": risk_band(p),
        "model_version": model_version(),
        "latency_ms": 0.0,
    }
