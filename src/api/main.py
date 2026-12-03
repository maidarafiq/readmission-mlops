"""Readmission risk API (production version).

    python -m uvicorn src.api.main:app --port 8000        then open http://localhost:8000/docs

What it does
  * POST /predict        score one encounter: features are fetched from the database by
                         encounter_id, the champion model scores them, the answer includes the
                         risk band and the main reasons, and the request is written to
                         mlops.prediction_log (also when it fails).
  * POST /predict/batch  the same for up to 1000 encounters in one call (used by the replay).
  * GET  /health         is the model loaded and the database reachable?
  * GET  /model          which model version is live and how it scored when it was promoted.
  * POST /admin/reload   load the champion again from disk (after a new model is promoted).
                         Needs the ADMIN_API_KEY environment variable and the X-Admin-Key header.

Logging never breaks a prediction: if the log write fails, the caller still gets the answer.
"""
import json
import logging
import math
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import joblib
import pandas as pd
import sqlalchemy as sa
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src import config, db

log = logging.getLogger("readmission.api")
TOP_REASONS = 5
ID_PATTERN = r"^E\d+$"


# ----------------------------------------------------------------- model holder
class ModelStore:
    """Holds the live model. Replaced as a whole on reload, so a request never sees half a model."""

    def __init__(self):
        self.model = None
        self.meta = {}
        self.label = "none"
        self.schema = None
        self.loaded_at = None

    def load(self):
        model = joblib.load(config.CHAMPION_PATH)
        meta = json.loads(config.CHAMPION_META_PATH.read_text())
        schema = db.load_schema()
        self.model, self.meta, self.schema = model, meta, schema
        self.label = config.model_label(meta["version"])
        self.loaded_at = datetime.now(timezone.utc)

    def try_load(self):
        try:
            self.load()
        except Exception as e:  # missing file, bad pickle ...
            self.model = None
            log.error("champion model could not be loaded: %s", e)


store = ModelStore()


@asynccontextmanager
async def lifespan(app):
    store.try_load()
    yield


app = FastAPI(title="Readmission Risk API", version="1.0", lifespan=lifespan)


# ----------------------------------------------------------------- request / response
class PredictRequest(BaseModel):
    encounter_id: str = Field(pattern=ID_PATTERN, examples=["E92419716"])
    source: str = Field(default="api", pattern=r"^[a-z_]{1,20}$")
    predicted_at: Optional[datetime] = Field(
        default=None, description="Simulated time of the prediction (demo replay). Default: now.")


class BatchRequest(BaseModel):
    encounter_ids: list[str] = Field(min_length=1, max_length=1000)
    source: str = Field(default="batch", pattern=r"^[a-z_]{1,20}$")
    predicted_at: Optional[datetime] = None


class Reason(BaseModel):
    feature: str
    value: Optional[object] = None
    impact: float


class Prediction(BaseModel):
    encounter_id: str
    readmission_probability: float
    risk_band: str
    model_version: str
    latency_ms: float
    top_reasons: list[Reason]
    prediction_id: Optional[int] = None


# ----------------------------------------------------------------- helpers
def _jsonable(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, "item"):
        v = v.item()
        if isinstance(v, float) and math.isnan(v):
            return None
    return v if isinstance(v, (int, float, str, bool)) else str(v)


def top_reasons(contrib_row: pd.Series, x_row: pd.Series, n=TOP_REASONS):
    """The n features that pushed this patient's risk the most (up or down), with their values."""
    c = contrib_row.drop("bias", errors="ignore")
    top = c.reindex(c.abs().sort_values(ascending=False).index)[:n]
    return [{"feature": f, "value": _jsonable(x_row[f]), "impact": round(float(v), 4)}
            for f, v in top.items()]


def _utc(ts):
    if ts is None:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


_INSERT = sa.text("""
    INSERT INTO mlops.prediction_log
      (request_id, encounter_id, model_version, risk_score, risk_band, top_reasons,
       latency_ms, status, error_message, source, predicted_at)
    VALUES (:request_id, :encounter_id, :model_version, :risk_score, :risk_band,
            CAST(:top_reasons AS JSONB), :latency_ms, :status, :error_message, :source,
            COALESCE(:predicted_at, now()))
    RETURNING prediction_id""")


def log_rows(rows):
    """Write rows to mlops.prediction_log. Returns the new ids, or Nones if the write failed."""
    try:
        with db.get_engine().begin() as con:
            return [con.execute(_INSERT, r).scalar() for r in rows]
    except Exception as e:
        log.warning("prediction log failed (%d rows): %s", len(rows), e)
        return [None] * len(rows)


def _row(enc, version, status, source, ts, latency, p=None, reasons=None, error=None):
    return {"request_id": str(uuid.uuid4()), "encounter_id": enc, "model_version": version,
            "risk_score": None if p is None else round(float(p), 6),
            "risk_band": None if p is None else config.risk_band(p),
            "top_reasons": None if reasons is None else json.dumps(reasons),
            "latency_ms": round(latency, 2), "status": status, "error_message": error,
            "source": source, "predicted_at": _utc(ts)}


def _require_model():
    if store.model is None:
        raise HTTPException(503, "no champion model is loaded")


def score(ids, source, predicted_at):
    """Score encounters. Returns (predictions, missing_ids). Failures are logged and re-raised."""
    _require_model()
    t0 = time.perf_counter()
    try:
        X = db.read_features(schema=store.schema, ids=ids)
        found = [i for i in dict.fromkeys(ids) if i in X.index]
        missing = [i for i in dict.fromkeys(ids) if i not in X.index]
        X = X.loc[found]
        probs, contrib = [], None
        if len(X):
            probs = store.model.predict_proba(X)[:, 1]
            contrib = store.model.contributions(X)
    except Exception as e:
        ms = (time.perf_counter() - t0) * 1000
        log_rows([_row(i, store.label, "error", source, predicted_at, ms, error=str(e)[:300])
                  for i in dict.fromkeys(ids)])
        raise HTTPException(500, "prediction failed") from e
    ms = (time.perf_counter() - t0) * 1000
    each = ms / max(len(ids), 1)               # per-request share when scoring a batch
    reasons = [top_reasons(contrib.loc[i], X.loc[i]) for i in found]
    rows = [_row(i, store.label, "ok", source, predicted_at, each, p, r)
            for i, p, r in zip(found, probs, reasons)]
    rows += [_row(i, store.label, "error", source, predicted_at, each, error="encounter not found")
             for i in missing]
    ids_out = log_rows(rows)
    preds = [Prediction(encounter_id=i, readmission_probability=round(float(p), 6),
                        risk_band=config.risk_band(p), model_version=store.label,
                        latency_ms=round(each, 2), top_reasons=r, prediction_id=pid)
             for i, p, r, pid in zip(found, probs, reasons, ids_out)]
    return preds, missing


# ----------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    db_ok = True
    try:
        with db.get_engine().connect() as con:
            con.execute(sa.text("select 1"))
    except Exception:
        db_ok = False
    model_ok = store.model is not None
    return {"status": "ok" if (model_ok and db_ok) else "degraded",
            "model_loaded": model_ok, "database": "up" if db_ok else "down",
            "model_version": store.label}


@app.get("/model")
def model_info():
    _require_model()
    m = store.meta
    return {"model_name": m.get("model_name"), "model_version": store.label,
            "threshold": m.get("threshold"), "n_features": m.get("n_features"),
            "validation_metrics": m.get("validation_metrics"),
            "promoted_at": m.get("promoted_at"), "loaded_at": store.loaded_at.isoformat(),
            "risk_bands": {"low": f"< {config.RISK_LOW_MAX}",
                           "medium": f"{config.RISK_LOW_MAX} to < {config.RISK_MEDIUM_MAX}",
                           "high": f">= {config.RISK_MEDIUM_MAX}"}}


@app.post("/predict", response_model=Prediction)
def predict(req: PredictRequest):
    preds, missing = score([req.encounter_id], req.source, req.predicted_at)
    if missing:
        raise HTTPException(404, f"no features found for encounter {req.encounter_id}")
    return preds[0]


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    bad = [i for i in req.encounter_ids if not isinstance(i, str) or not re.match(ID_PATTERN, i)]
    if bad:
        raise HTTPException(422, f"invalid encounter ids: {bad[:5]}")
    preds, missing = score(req.encounter_ids, req.source, req.predicted_at)
    return {"model_version": store.label, "n_scored": len(preds), "not_found": missing,
            "predictions": preds}


@app.post("/admin/reload")
def reload_model(x_admin_key: Optional[str] = Header(default=None)):
    key = os.environ.get("ADMIN_API_KEY")
    if not key or x_admin_key != key:
        raise HTTPException(403, "reload is disabled or the key is wrong")
    previous = store.label
    store.load()
    return {"previous": previous, "model_version": store.label}
