"""Prediction logging for monitoring. Owner: Person 5.

Every prediction the API makes is written to a SQLite database, one row per
request. True outcomes (readmitted within 30 days or not) are only known about
30 days after discharge, so the `label` column starts empty and is filled in
later with add_labels(). Monitoring then reads the log back with
read_predictions().

The API calls it like this:

    from src.monitoring.logger import log_prediction
    log_prediction("E92419716", 0.27, model_version="1", latency_ms=41.0,
                   risk_band="high", features={"age": 71, "los_days": 4.2})

Design choices:
  * Logging must never break a prediction: database errors are caught,
    reported as a warning, and the function returns False.
  * `ts` can be passed explicitly, so the replay simulation can log
    predictions at simulated dates instead of today's date.
  * Only a few key features are stored (as JSON), not all 378 columns.
  * The database location defaults to monitoring/predictions.db and can be
    changed with the MONITORING_DB environment variable. On a hosting service
    whose disk is wiped on restart, point this at a persistent volume or move
    the same table to a hosted Postgres database.
"""
import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "monitoring" / "predictions.db"

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT    NOT NULL,          -- when the prediction was made (UTC, ISO format)
    encounter_id  TEXT    NOT NULL,
    discharge_dt  TEXT,                      -- lets monitoring group by discharge month
    probability   REAL,                      -- NULL when the request failed
    risk_band     TEXT,
    model_version TEXT    NOT NULL,
    latency_ms    REAL,
    status        TEXT    NOT NULL DEFAULT 'ok',   -- 'ok' or 'error'
    error         TEXT,
    features      TEXT,                      -- JSON of the key features at prediction time
    label         INTEGER,                   -- 1 readmitted / 0 not; filled in ~30 days later
    label_ts      TEXT                       -- when the label arrived
);
CREATE INDEX IF NOT EXISTS idx_pred_encounter ON predictions(encounter_id);
CREATE INDEX IF NOT EXISTS idx_pred_ts        ON predictions(ts);
"""


def db_path() -> Path:
    return Path(os.getenv("MONITORING_DB", DEFAULT_DB))


def _connect(path=None) -> sqlite3.Connection:
    path = Path(path or db_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(_SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iso(value) -> str | None:
    if value is None:
        return None
    return pd.Timestamp(value).isoformat()


def _clean(features: dict | None) -> str | None:
    """JSON-encode features, turning numpy numbers and NaN into plain JSON values."""
    if not features:
        return None
    out = {}
    for k, v in features.items():
        if v is None or (isinstance(v, float) and v != v) or pd.isna(v):
            out[k] = None
        elif hasattr(v, "item"):
            out[k] = v.item()
        else:
            out[k] = v
    return json.dumps(out)


def log_prediction(encounter_id: str, probability: float, model_version: str,
                   latency_ms: float = None, risk_band: str = None,
                   features: dict = None, discharge_dt=None, ts=None, path=None) -> bool:
    """Record one successful prediction. Returns True if it was written."""
    try:
        with _connect(path) as conn:
            conn.execute(
                "INSERT INTO predictions (ts, encounter_id, discharge_dt, probability, risk_band,"
                " model_version, latency_ms, status, features) VALUES (?,?,?,?,?,?,?,'ok',?)",
                (_iso(ts) or _now(), str(encounter_id), _iso(discharge_dt), float(probability),
                 risk_band, str(model_version), latency_ms, _clean(features)),
            )
        return True
    except (sqlite3.Error, OSError, ValueError, TypeError) as e:
        log.warning("prediction log failed for %s: %s", encounter_id, e)
        return False


def log_error(encounter_id: str, model_version: str, error: str,
              latency_ms: float = None, ts=None, path=None) -> bool:
    """Record a failed request, so the error rate can be monitored."""
    try:
        with _connect(path) as conn:
            conn.execute(
                "INSERT INTO predictions (ts, encounter_id, model_version, latency_ms, status, error)"
                " VALUES (?,?,?,?,'error',?)",
                (_iso(ts) or _now(), str(encounter_id), str(model_version), latency_ms, str(error)[:500]),
            )
        return True
    except (sqlite3.Error, OSError) as e:
        log.warning("error log failed for %s: %s", encounter_id, e)
        return False


def add_labels(labels, label_ts=None, path=None) -> int:
    """Attach true outcomes to logged predictions. Returns the number of rows updated.

    `labels` is a dict {encounter_id: 0 or 1} or a pandas Series indexed by encounter_id.
    Every logged prediction for that encounter gets the label.
    """
    items = labels.items() if hasattr(labels, "items") else labels
    rows = []
    for eid, y in items:
        if y not in (0, 1, True, False):
            raise ValueError(f"label for {eid} must be 0 or 1, got {y!r}")
        rows.append((int(y), _iso(label_ts) or _now(), str(eid)))
    with _connect(path) as conn:
        before = conn.total_changes
        conn.executemany(
            "UPDATE predictions SET label = ?, label_ts = ? WHERE encounter_id = ? AND status = 'ok'",
            rows,
        )
        return conn.total_changes - before


def read_predictions(start=None, end=None, labelled_only: bool = False,
                     include_errors: bool = False, path=None) -> pd.DataFrame:
    """Read the log back as a DataFrame, with the stored features as their own columns.

    start/end filter on the prediction time `ts` (start inclusive, end exclusive).
    """
    query, params = "SELECT * FROM predictions WHERE 1=1", []
    if start is not None:
        query += " AND ts >= ?"; params.append(_iso(start))
    if end is not None:
        query += " AND ts < ?"; params.append(_iso(end))
    if labelled_only:
        query += " AND label IS NOT NULL"
    if not include_errors:
        query += " AND status = 'ok'"
    with _connect(path) as conn:
        df = pd.read_sql_query(query + " ORDER BY ts, id", conn, params=params)

    for col in ["ts", "discharge_dt", "label_ts"]:
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    if df["features"].notna().any():
        feats = pd.json_normalize(df["features"].map(lambda s: json.loads(s) if s else {}))
        df = pd.concat([df.drop(columns="features"), feats.set_index(df.index)], axis=1)
    else:
        df = df.drop(columns="features")
    return df
