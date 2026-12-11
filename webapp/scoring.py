"""Scoring with the live model: one patient (with optional edits) or every reserved patient."""
import json
import math

import numpy as np
import pandas as pd
import sqlalchemy as sa
from psycopg2.extras import execute_values

from src import config, db

COHORTS = ("future_dev", "future_demo")
CHUNK = 3000


def _jsonable(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return None
    if hasattr(v, "item"):
        v = v.item()
        if isinstance(v, float) and math.isnan(v):
            return None
    return v if isinstance(v, (int, float, str, bool)) else str(v)


def reasons_from(contrib: pd.DataFrame, X: pd.DataFrame, n: int = 5) -> list:
    """For every row, the n inputs that moved the risk most (up or down), with their values."""
    c = contrib.drop(columns="bias", errors="ignore")
    cols = c.columns.to_numpy()
    arr = c.to_numpy()
    vals = X[list(c.columns)].to_numpy(dtype=object)
    top = np.argsort(-np.abs(arr), axis=1)[:, :n]
    return [[{"feature": cols[j], "value": _jsonable(vals[i, j]), "impact": round(float(arr[i, j]), 4)}
             for j in top[i]] for i in range(len(arr))]


def predict_one(model, row: pd.DataFrame, overrides: dict = None) -> dict:
    """Score one patient record. overrides = {model input: new value} (None = not recorded)."""
    X = row.copy()
    for c in model.cat_cols:
        X[c] = X[c].astype(object)
    for k, v in (overrides or {}).items():
        if k in model.cat_cols:
            X[k] = v if v is not None else np.nan
        else:
            X[k] = X[k].astype(float)
            X[k] = np.nan if v is None else float(v)
    p = float(model.predict_proba(X)[:, 1][0])
    contrib = model.contributions(X)
    return {"probability": p, "band": config.risk_band(p),
            "contrib": contrib.drop(columns="bias").iloc[0],
            "reasons": reasons_from(contrib, X, n=12)[0], "row": X}


def score_all(engine, model, meta, log=print) -> int:
    """Score every future_dev and future_demo patient with the live model and store the results."""
    label = config.model_label(meta["version"])
    schema = db.load_schema()
    out = []
    for cohort in COHORTS:
        X = db.read_features(cohort, schema=schema, engine=engine)
        log(f"scoring {len(X):,} patients ({cohort}) with model {label}")
        for start in range(0, len(X), CHUNK):
            Xc = X.iloc[start:start + CHUNK]
            p = model.predict_proba(Xc)[:, 1]
            reasons = reasons_from(model.contributions(Xc), Xc, n=5)
            out += [(e, cohort, label, float(pi), config.risk_band(pi), json.dumps(r))
                    for e, pi, r in zip(Xc.index, p, reasons)]
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("DELETE FROM mlops.patient_scores")
        execute_values(cur, "INSERT INTO mlops.patient_scores "
                            "(encounter_id, cohort, model_version, risk_score, risk_band, top_reasons) VALUES %s",
                       out, template="(%s, %s, %s, %s, %s, %s::jsonb)", page_size=2000)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()
    log(f"stored {len(out):,} scores")
    return len(out)


def save_staff_prediction(engine, username, encounter_id, label, res, original_p, edited, reasons):
    with engine.begin() as con:
        con.execute(sa.text("""
            INSERT INTO mlops.staff_predictions
              (username, encounter_id, model_version, risk_score, risk_band, original_risk_score,
               edited_fields, top_reasons)
            VALUES (:u, :e, :v, :p, :b, :o, CAST(:ed AS JSONB), CAST(:r AS JSONB))"""),
            {"u": username, "e": encounter_id, "v": label, "p": res["probability"], "b": res["band"],
             "o": original_p, "ed": json.dumps(edited, default=str), "r": json.dumps(reasons[:8])})
