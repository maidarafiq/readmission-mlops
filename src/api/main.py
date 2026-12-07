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

Security (see docs/security.md)
  * API_KEYS (comma separated) switches on the X-API-Key check for /predict*, /model. If it is
    not set the API runs open, for development only, and says so in the log.
  * /health is open (the load balancer needs it); /admin/* needs X-Admin-Key = ADMIN_API_KEY.
  * Requests are limited per client (RATE_LIMIT_PER_MIN) and to 1 MB; batches to 500 ids.
  * predicted_at (a back-dated prediction time, used by the demo replay) is honoured only when
    ALLOW_BACKDATING=1, so a client cannot rewrite the monitoring history.

Logging never breaks a prediction: if the log write fails, the caller still gets the answer.
"""
import hashlib
import hmac
import json
import logging
import math
import os
import re
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import joblib
import pandas as pd
import sqlalchemy as sa
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from src import config, db
from src.monitoring.thresholds import load_thresholds

log = logging.getLogger("readmission.api")
TOP_REASONS = 5
ID_PATTERN = r"^E\d+$"
MAX_BATCH = 500
MAX_BODY_BYTES = 1_000_000
# the few features stored with every prediction so monitoring can compare inputs with training
KEY_FEATURES = load_thresholds()["input_drift"]["key_features"]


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
    if not _api_keys():
        log.warning("API_KEYS is not set: the API accepts requests without a key (development only)")
    yield


app = FastAPI(title="Readmission Risk API", version="1.1", lifespan=lifespan)

# ----------------------------------------------------------------- security
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)


def _api_keys():
    return [k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()]


def require_key(key: Optional[str] = Depends(api_key_header)):
    """Reject requests without a valid X-API-Key (when API_KEYS is set)."""
    keys = _api_keys()
    if not keys:
        return
    if not key or not any(hmac.compare_digest(key.encode(), k.encode()) for k in keys):
        raise HTTPException(401, "missing or invalid API key")


def require_admin(key: Optional[str] = Depends(admin_key_header)):
    admin = os.environ.get("ADMIN_API_KEY")
    if not admin or not key or not hmac.compare_digest(key.encode(), admin.encode()):
        raise HTTPException(403, "admin actions are disabled or the key is wrong")


_hits: dict = defaultdict(deque)


def _rate_limited(who: str) -> bool:
    limit = int(os.environ.get("RATE_LIMIT_PER_MIN", "600"))
    now = time.monotonic()
    if len(_hits) > 10_000:
        _hits.clear()
    q = _hits[who]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(now)
    return False


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.url.path != "/health":
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "request too large"}, status_code=413)
        raw = request.headers.get("x-api-key") or (request.client.host if request.client else "?")
        who = hashlib.sha256(raw.encode()).hexdigest()[:16]
        if _rate_limited(who):
            return JSONResponse({"detail": "rate limit exceeded"}, status_code=429,
                                headers={"Retry-After": "60"})
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    return response


# ----------------------------------------------------------------- request / response
class PredictRequest(BaseModel):
    encounter_id: str = Field(pattern=ID_PATTERN, examples=["E92419716"])
    source: str = Field(default="api", pattern=r"^[a-z_]{1,20}$")
    predicted_at: Optional[datetime] = Field(
        default=None, description="Simulated time of the prediction (demo replay). Default: now.")


class BatchRequest(BaseModel):
    encounter_ids: list[str] = Field(min_length=1, max_length=MAX_BATCH)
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
       latency_ms, status, error_message, source, predicted_at, key_features, discharge_dt)
    VALUES (:request_id, :encounter_id, :model_version, :risk_score, :risk_band,
            CAST(:top_reasons AS JSONB), :latency_ms, :status, :error_message, :source,
            COALESCE(:predicted_at, now()), CAST(:key_features AS JSONB), :discharge_dt)
    RETURNING prediction_id""")


def log_rows(rows):
    """Write rows to mlops.prediction_log. Returns the new ids, or Nones if the write failed."""
    try:
        with db.get_engine().begin() as con:
            return [con.execute(_INSERT, r).scalar() for r in rows]
    except Exception as e:
        log.warning("prediction log failed (%d rows): %s", len(rows), e)
        return [None] * len(rows)


def _row(enc, version, status, source, ts, latency, p=None, reasons=None, error=None,
         key_features=None, discharge_dt=None):
    return {"key_features": None if key_features is None else json.dumps(key_features),
            "discharge_dt": None if discharge_dt is None else pd.Timestamp(discharge_dt).tz_localize(None),
            "request_id": str(uuid.uuid4()), "encounter_id": enc, "model_version": version,
            "risk_score": None if p is None else round(float(p), 6),
            "risk_band": None if p is None else config.risk_band(p),
            "top_reasons": None if reasons is None else json.dumps(reasons),
            "latency_ms": round(latency, 2), "status": status, "error_message": error,
            "source": source, "predicted_at": _utc(ts)}


def _require_model():
    if store.model is None:
        raise HTTPException(503, "no champion model is loaded")


def _ts_lookup(predicted_at):
    """A single time for every row, or a Series {encounter_id: time} (the demo replay)."""
    if isinstance(predicted_at, pd.Series):
        return lambda i: predicted_at.get(i)
    return lambda i: predicted_at


def score(ids, source, predicted_at):
    """Score encounters whose features are in the database. Returns (predictions, missing_ids)."""
    _require_model()
    t0 = time.perf_counter()
    try:
        X = db.read_features(schema=store.schema, ids=ids)
    except Exception as e:
        ms = (time.perf_counter() - t0) * 1000
        ts = _ts_lookup(predicted_at)
        log_rows([_row(i, store.label, "error", source, ts(i), ms, error=str(e)[:300])
                  for i in dict.fromkeys(ids)])
        raise HTTPException(500, "prediction failed") from e
    return score_frame(X, ids, source, predicted_at, t0=t0)


def score_frame(X, ids, source, predicted_at, t0=None, discharge_dts=None, latency_scale=1.0):
    """Score a table of features (index = encounter_id), log every row, return (predictions, missing).

    This is the one scoring path: the API reads X from the database, the demo replay passes a
    table it built itself, and both get the same model, bands, reasons and log rows.
    """
    _require_model()
    t0 = time.perf_counter() if t0 is None else t0
    ts = _ts_lookup(predicted_at)
    when = (lambda i: discharge_dts.get(i)) if discharge_dts is not None else (lambda i: None)
    try:
        found = [i for i in dict.fromkeys(ids) if i in X.index]
        missing = [i for i in dict.fromkeys(ids) if i not in X.index]
        X = X.loc[found]
        probs, contrib = [], None
        if len(X):
            probs = store.model.predict_proba(X)[:, 1]
            contrib = store.model.contributions(X)
    except Exception as e:
        ms = (time.perf_counter() - t0) * 1000
        log_rows([_row(i, store.label, "error", source, ts(i), ms, error=str(e)[:300])
                  for i in dict.fromkeys(ids)])
        raise HTTPException(500, "prediction failed") from e
    ms = (time.perf_counter() - t0) * 1000 * latency_scale
    each = ms / max(len(ids), 1)               # per-request share when scoring a batch
    reasons = [top_reasons(contrib.loc[i], X.loc[i]) for i in found]
    keys = [{k: _jsonable(X.loc[i, k]) for k in KEY_FEATURES if k in X.columns} for i in found]
    rows = [_row(i, store.label, "ok", source, ts(i), each, p, r, key_features=k, discharge_dt=when(i))
            for i, p, r, k in zip(found, probs, reasons, keys)]
    rows += [_row(i, store.label, "error", source, ts(i), each, error="encounter not found")
             for i in missing]
    ids_out = log_rows(rows)
    preds = [Prediction(encounter_id=i, readmission_probability=round(float(p), 6),
                        risk_band=config.risk_band(p), model_version=store.label,
                        latency_ms=round(each, 2), top_reasons=r, prediction_id=pid)
             for i, p, r, pid in zip(found, probs, reasons, ids_out)]
    return preds, missing


def _backdated(req_time):
    """Only honour a client-supplied prediction time when the operator allowed it."""
    return req_time if os.environ.get("ALLOW_BACKDATING") == "1" else None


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


@app.get("/model", dependencies=[Depends(require_key)])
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


@app.post("/predict", response_model=Prediction, dependencies=[Depends(require_key)])
def predict(req: PredictRequest):
    preds, missing = score([req.encounter_id], req.source, _backdated(req.predicted_at))
    if missing:
        raise HTTPException(404, f"no features found for encounter {req.encounter_id}")
    return preds[0]


@app.post("/predict/batch", dependencies=[Depends(require_key)])
def predict_batch(req: BatchRequest):
    bad = [i for i in req.encounter_ids if not isinstance(i, str) or not re.match(ID_PATTERN, i)]
    if bad:
        raise HTTPException(422, f"invalid encounter ids: {bad[:5]}")
    preds, missing = score(req.encounter_ids, req.source, _backdated(req.predicted_at))
    return {"model_version": store.label, "n_scored": len(preds), "not_found": missing,
            "predictions": preds}


@app.post("/admin/reload", dependencies=[Depends(require_admin)])
def reload_model():
    previous = store.label
    store.load()
    return {"previous": previous, "model_version": store.label}
