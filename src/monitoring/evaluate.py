"""Monitoring checks: read the prediction log, judge it against thresholds.yaml, store the result.

    python -m src.monitoring.evaluate              evaluate at the replay's simulated "now"
    python -m src.monitoring.evaluate --live       evaluate at the real current time

Every run writes one row per metric to mlops.monitoring_metrics, for the model that is live:

    auc                 ranking quality on patients whose outcome is known (lags by 30 days)
    brier               accuracy of the predicted probabilities (informational)
    calibration_gap     |average predicted risk - observed readmission rate|
    psi_max             biggest shift of a key input feature versus the data the model was trained on
    prediction_psi      shift of the predicted risks themselves (needs no outcomes: earliest warning)
    latency_p95_ms      95th percentile response time, failed requests included
    error_rate          share of requests that failed
    high_risk_share_change   change in the share of patients flagged high risk (business KPI)
    volume              predictions in the window (informational)
    retrain_trigger     1 when a metric that is allowed to start retraining is in alert

Every row carries its status (ok / warn / alert / insufficient_data), the thresholds it was judged
against, how many patients it rests on and the details behind it, so the dashboard needs no logic.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
import sqlalchemy as sa
from sklearn.metrics import brier_score_loss, roc_auc_score

from src import config, db
from src.monitoring.drift import feature_drift, prediction_drift
from src.monitoring.thresholds import ALERT, OK, WARN, classify, load_thresholds

INSUFFICIENT = "insufficient_data"
_SEVERITY = {OK: 0, INSUFFICIENT: 0, WARN: 1, ALERT: 2}
# which thresholds.yaml section each metric belongs to (used by retraining.trigger_on)
SECTION = {"auc": "model_quality", "calibration_gap": "calibration", "psi_max": "input_drift",
           "prediction_psi": "prediction_drift", "latency_p95_ms": "service", "error_rate": "service",
           "high_risk_share_change": "business_kpi"}


def _utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


# ----------------------------------------------------------------- reference data
_ref_cache: dict = {}


def reference_paths(label: str):
    return (config.MODELS_DIR / f"reference_{label}_features.parquet",
            config.MODELS_DIR / f"reference_{label}_probs.npy")


def save_reference(label: str, features: pd.DataFrame, probs) -> None:
    """Remember what 'normal' looked like for a model: its training inputs and its predictions."""
    fpath, ppath = reference_paths(label)
    config.MODELS_DIR.mkdir(exist_ok=True)
    features.reset_index(drop=True).to_parquet(fpath)
    np.save(ppath, np.asarray(probs, dtype=float))
    _ref_cache.pop(label, None)


def _build_v1_reference(model, key_features, engine):
    """Training inputs of the first model = the train partition; its predictions = the validation partition."""
    cols = ", ".join(f"f.{db._q(c)}" for c in key_features)
    with engine.connect() as con:
        feats = pd.read_sql_query(sa.text(
            f"SELECT {cols} FROM features.encounter_features f "
            "JOIN features.encounter_split s USING (encounter_id) WHERE s.split = 'train'"), con)
    X = db.read_features("validation", engine=engine)
    return feats.astype(float), model.predict_proba(X)[:, 1]


def get_reference(label: str, key_features, engine, model=None):
    """(reference features, reference predictions) for a model version, cached on disk and in memory."""
    if label in _ref_cache:
        return _ref_cache[label]
    fpath, ppath = reference_paths(label)
    if not (fpath.exists() and ppath.exists()):
        model = model or joblib.load(config.CHAMPION_PATH)
        feats, probs = _build_v1_reference(model, key_features, engine)
        try:
            save_reference(label, feats, probs)
        except OSError:
            pass                                   # a read-only models folder: keep it in memory only
    else:
        feats, probs = pd.read_parquet(fpath), np.load(ppath)
    _ref_cache[label] = (feats[list(key_features)].astype(float), np.asarray(probs, dtype=float))
    return _ref_cache[label]


# ----------------------------------------------------------------- reading the log
def _fetch(engine, label, start, now) -> pd.DataFrame:
    q = sa.text("""
        SELECT p.encounter_id, p.predicted_at, p.risk_score, p.risk_band, p.latency_ms, p.status,
               p.key_features, l.readmit_30d AS label
        FROM mlops.prediction_log p
        LEFT JOIN mlops.label_feedback l
               ON l.encounter_id = p.encounter_id AND l.received_at <= :now
        WHERE p.model_version = :v AND p.predicted_at > :start AND p.predicted_at <= :now
        ORDER BY p.predicted_at""")
    with engine.connect() as con:
        df = pd.read_sql_query(q, con, params={"v": label, "start": start.to_pydatetime(),
                                               "now": now.to_pydatetime()})
    df["predicted_at"] = pd.to_datetime(df["predicted_at"], utc=True)
    for c in ("risk_score", "latency_ms"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _row(name, value, n, status, warn=None, alert=None, details=None) -> dict:
    return {"metric_name": name, "metric_value": None if value is None else float(value),
            "window_n": None if n is None else int(n), "warn_threshold": warn,
            "alert_threshold": alert, "status": status, "details": details or {}}


# ----------------------------------------------------------------- the checks
def evaluate(sim_now, engine=None, thresholds=None, write=True) -> dict:
    t = thresholds or load_thresholds()
    engine = engine or db.get_engine()
    meta = json.loads(config.CHAMPION_META_PATH.read_text())
    label = config.model_label(meta["version"])
    champion_auc = float((meta.get("validation_metrics") or {}).get("roc_auc", np.nan))
    now = _utc(sim_now)

    sched = t["schedule"]
    window = timedelta(days=sched["window_days"])
    qwindow = timedelta(days=sched["quality_window_days"])
    delay = timedelta(days=sched["label_delay_days"])
    df = _fetch(engine, label, now - max(window, delay + qwindow), now)

    recent = df[df.predicted_at > now - window]
    recent_ok = recent[recent.status == "ok"]
    q_lo, q_hi = now - delay - qwindow, now - delay
    labelled = df[(df.predicted_at > q_lo) & (df.predicted_at <= q_hi)
                  & (df.status == "ok") & df.label.notna()]

    rows = []

    # --- model quality (needs outcomes)
    mq = t["model_quality"]
    n_lab, n_pos = len(labelled), int(labelled.label.sum()) if len(labelled) else 0
    enough = n_lab >= mq["min_labelled_rows"] and n_pos >= mq["min_positives"]
    if enough and labelled.label.nunique() == 2:
        y, p = labelled.label.astype(int).to_numpy(), labelled.risk_score.to_numpy(float)
        auc = roc_auc_score(y, p)
        drop = champion_auc - auc
        rows.append(_row("auc", auc, n_lab, classify(drop, mq["auc_drop_warn"], mq["auc_drop_alert"]),
                         champion_auc - mq["auc_drop_warn"], champion_auc - mq["auc_drop_alert"],
                         {"champion_auc": champion_auc, "drop": drop, "positives": n_pos}))
        rows.append(_row("brier", brier_score_loss(y, p), n_lab, OK, details={"positives": n_pos}))
        cal = t["calibration"]
        gap = abs(float(p.mean()) - float(y.mean()))
        rows.append(_row("calibration_gap", gap, n_lab, classify(gap, cal["gap_warn"], cal["gap_alert"]),
                         cal["gap_warn"], cal["gap_alert"],
                         {"mean_predicted": float(p.mean()), "observed_rate": float(y.mean())}))
    else:
        why = {"labelled_rows": n_lab, "positives": n_pos, "needed_rows": mq["min_labelled_rows"],
               "needed_positives": mq["min_positives"]}
        rows.append(_row("auc", None, n_lab, INSUFFICIENT, champion_auc - mq["auc_drop_warn"],
                         champion_auc - mq["auc_drop_alert"], why))
        cal = t["calibration"]
        rows.append(_row("calibration_gap", None, n_lab, INSUFFICIENT, cal["gap_warn"], cal["gap_alert"], why))

    # --- input and prediction drift (no outcomes needed)
    ref_feats, ref_probs = get_reference(label, t["input_drift"]["key_features"], engine)
    idr, pdr = t["input_drift"], t["prediction_drift"]
    cur_feats = pd.DataFrame([r if isinstance(r, dict) else {} for r in recent_ok.key_features])
    if len(cur_feats) and all(f in cur_feats for f in idr["key_features"]):
        report, summary = feature_drift(ref_feats, cur_feats.astype(float), thresholds=t)
        rows.append(_row("psi_max", summary["max_psi"], len(cur_feats), summary["status"],
                         idr["psi_warn"], idr["psi_alert"],
                         {"by_feature": {r.feature: (None if pd.isna(r.psi) else float(r.psi))
                                         for r in report.itertuples()},
                          "alert_features": summary["alert_features"],
                          "warn_features": summary["warn_features"]}))
    else:
        rows.append(_row("psi_max", None, len(cur_feats), INSUFFICIENT, idr["psi_warn"], idr["psi_alert"]))
    if len(recent_ok) >= idr["min_rows"]:
        pd_res = prediction_drift(ref_probs, recent_ok.risk_score.to_numpy(float), t)
        rows.append(_row("prediction_psi", pd_res["psi"], len(recent_ok), pd_res["status"],
                         pdr["psi_warn"], pdr["psi_alert"],
                         {"reference_mean": pd_res["ref_mean_prob"], "current_mean": pd_res["cur_mean_prob"]}))
    else:
        rows.append(_row("prediction_psi", None, len(recent_ok), INSUFFICIENT, pdr["psi_warn"], pdr["psi_alert"]))

    # --- service health
    sv = t["service"]
    if len(recent):
        p95 = float(np.percentile(recent.latency_ms.dropna(), 95)) if recent.latency_ms.notna().any() else None
        err = float((recent.status == "error").mean())
        rows.append(_row("latency_p95_ms", p95, len(recent),
                         classify(p95, sv["latency_p95_ms_warn"], sv["latency_p95_ms_alert"]),
                         sv["latency_p95_ms_warn"], sv["latency_p95_ms_alert"]))
        rows.append(_row("error_rate", err, len(recent),
                         classify(err, sv["error_rate_warn"], sv["error_rate_alert"]),
                         sv["error_rate_warn"], sv["error_rate_alert"]))
    else:
        rows.append(_row("latency_p95_ms", None, 0, INSUFFICIENT, sv["latency_p95_ms_warn"], sv["latency_p95_ms_alert"]))
        rows.append(_row("error_rate", None, 0, INSUFFICIENT, sv["error_rate_warn"], sv["error_rate_alert"]))

    # --- business KPI: share of discharges flagged high risk
    bk = t["business_kpi"]
    ref_share = float((ref_probs >= config.RISK_MEDIUM_MAX).mean())
    if len(recent_ok) >= idr["min_rows"]:
        share = float((recent_ok.risk_band == "high").mean())
        change = abs(share - ref_share)
        rows.append(_row("high_risk_share_change", change, len(recent_ok),
                         classify(change, bk["high_risk_share_change_warn"], bk["high_risk_share_change_alert"]),
                         bk["high_risk_share_change_warn"], bk["high_risk_share_change_alert"],
                         {"share_now": share, "share_reference": ref_share}))
    else:
        rows.append(_row("high_risk_share_change", None, len(recent_ok), INSUFFICIENT,
                         bk["high_risk_share_change_warn"], bk["high_risk_share_change_alert"]))
    rows.append(_row("volume", len(recent_ok), len(recent_ok), OK))

    # --- verdict
    overall = max((r["status"] for r in rows), key=lambda s: _SEVERITY[s])
    overall = OK if overall == INSUFFICIENT else overall
    trigger_sections = set(t["retraining"]["trigger_on"])
    trigger = any(r["status"] == ALERT and SECTION.get(r["metric_name"]) in trigger_sections for r in rows)
    rows.append(_row("retrain_trigger", float(trigger), None, ALERT if trigger else OK,
                     details={"trigger_on": sorted(trigger_sections)}))

    if write:
        _store(engine, now, label, rows)
    return {"sim_time": now, "model_version": label, "rows": rows, "overall": overall,
            "retrain_recommended": trigger}


def _store(engine, now, label, rows):
    sim_time = now.tz_convert("UTC").tz_localize(None).to_pydatetime()
    with engine.begin() as con:
        con.execute(sa.text("DELETE FROM mlops.monitoring_metrics WHERE sim_time = :t AND model_version = :v"),
                    {"t": sim_time, "v": label})
        con.execute(sa.text("""
            INSERT INTO mlops.monitoring_metrics
              (sim_time, model_version, metric_name, metric_value, window_n, warn_threshold,
               alert_threshold, status, details)
            VALUES (:t, :v, :name, :val, :n, :warn, :alert, :status, CAST(:details AS JSONB))"""),
            [{"t": sim_time, "v": label, "name": r["metric_name"], "val": r["metric_value"],
              "n": r["window_n"], "warn": r["warn_threshold"], "alert": r["alert_threshold"],
              "status": r["status"], "details": json.dumps(r["details"], default=float)} for r in rows])


# ----------------------------------------------------------------- reading results back
def read_metrics(engine=None) -> pd.DataFrame:
    engine = engine or db.get_engine()
    with engine.connect() as con:
        df = pd.read_sql_query(sa.text(
            "SELECT sim_time, model_version, metric_name, metric_value, window_n, warn_threshold, "
            "alert_threshold, status, details FROM mlops.monitoring_metrics ORDER BY sim_time, metric_name"), con)
    df["sim_time"] = pd.to_datetime(df["sim_time"])
    return df


def latest_status(engine=None) -> dict:
    """The most recent evaluation as {metric_name: row}, plus the overall verdict."""
    df = read_metrics(engine)
    if df.empty:
        return {}
    last = df[df.sim_time == df.sim_time.max()]
    rows = {r.metric_name: r._asdict() for r in last.itertuples(index=False)}
    worst = max((r["status"] for k, r in rows.items() if k != "retrain_trigger"), key=lambda s: _SEVERITY[s])
    return {"sim_time": df.sim_time.max(), "rows": rows, "overall": OK if worst == INSUFFICIENT else worst}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="use the real current time instead of the replay clock")
    a = ap.parse_args(argv)
    if a.live:
        now = datetime.now(timezone.utc)
    else:
        from src.replay import get_state
        st = get_state()
        if st is None:
            raise SystemExit("no replay is running; use --live or start one with python -m src.replay init")
        now = st.sim_now
    res = evaluate(now)
    print(f"{res['sim_time']:%Y-%m-%d}  model {res['model_version']}  overall {res['overall'].upper()}")
    for r in res["rows"]:
        v = "-" if r["metric_value"] is None else f"{r['metric_value']:.4f}"
        print(f"  {r['metric_name']:<24} {v:>10}  {r['status']}")


if __name__ == "__main__":
    main()
