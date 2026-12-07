"""Retraining with a promotion gate: the MLOps feedback loop.

    python -m src.retrain                 detect -> retrain -> validate -> promote or reject
    python -m src.retrain --force         retrain even if monitoring shows no alert
    python -m src.retrain --rollback      put the previous champion back

What happens in one run
    1. Take the outcomes that have arrived since the replay started (labels lag by 30 days).
    2. Hold out the most recent labelled weeks. They are never used for training.
    3. Train a challenger on the original training data plus the live rows (live rows count more).
    4. Score champion and challenger on the same holdout rows.
    5. Promote only if the challenger is clearly better: AUC gain at least min_auc_gain, the 95%
       paired-bootstrap interval of the gain stays above zero, and the Brier score is not worse.
       Otherwise reject it and keep the current champion.
    6. Every attempt is written to mlops.retrain_runs, and every model is logged in MLflow.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sqlalchemy as sa
from sklearn.metrics import brier_score_loss, roc_auc_score

from src import config, db, train
from src.monitoring import evaluate as ev
from src.monitoring.thresholds import load_thresholds


def paired_bootstrap_gain(y, p_champion, p_challenger, n=1000, seed=7):
    """95% interval for AUC(challenger) - AUC(champion), resampling the same patients for both."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(p_champion), np.asarray(p_challenger)
    gains = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        gains.append(roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx]))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(lo), float(hi)


def _log_run(engine, **v):
    cols = ["sim_time", "trigger", "champion_version", "challenger_version", "train_rows",
            "holdout_rows", "champion_auc", "challenger_auc", "auc_gain", "gain_ci_low",
            "gain_ci_high", "champion_brier", "challenger_brier", "decision", "reason", "details"]
    row = {c: v.get(c) for c in cols}
    row["details"] = json.dumps(row["details"] or {}, default=str)
    sql = (f"INSERT INTO mlops.retrain_runs ({', '.join(cols)}) VALUES "
           f"({', '.join(':' + c if c != 'details' else 'CAST(:details AS JSONB)' for c in cols)})")
    with engine.begin() as con:
        con.execute(sa.text(sql), row)


def _reload_live_api():
    """Tell the running API (if there is one) to pick up the new champion."""
    import requests
    url, key = os.environ.get("API_URL"), os.environ.get("ADMIN_API_KEY")
    if not url:
        return "no API_URL set; the API loads the new model when it restarts"
    try:
        r = requests.post(f"{url.rstrip('/')}/admin/reload", headers={"X-Admin-Key": key or ""}, timeout=10)
        return f"API reload: HTTP {r.status_code}"
    except Exception as e:                              # the API being down must not undo a promotion
        return f"API reload failed: {e}"


def _reload_in_process():
    try:
        from src.api import main as api
        api.store.load()
    except Exception:
        pass


def retrain(engine=None, trigger="manual", force=True, log=print) -> dict:
    from src.replay import get_state, live_training_data, week_of  # noqa: F401
    engine = engine or db.get_engine()
    t = load_thresholds()
    rt = t["retraining"]
    st = get_state(engine)
    if st is None:
        raise RuntimeError("no replay is running, so there is no live data to learn from")
    meta = json.loads(config.CHAMPION_META_PATH.read_text())
    champ_label = config.model_label(meta["version"])

    def finish(decision, reason, **kw):
        _log_run(engine, sim_time=st.sim_now.tz_localize(None) if st.sim_now.tzinfo else st.sim_now,
                 trigger=trigger, champion_version=champ_label, decision=decision, reason=reason, **kw)
        log(f"retraining: {decision.upper()} - {reason}")
        return {"decision": decision, "reason": reason, **kw}

    if not force:
        status = ev.latest_status(engine)
        if not status or not status["rows"].get("retrain_trigger", {}).get("metric_value"):
            return finish("skipped", "monitoring shows no alert that allows retraining")

    X, y, weeks, _ = live_training_data(engine)
    if X is None or weeks.nunique() <= rt["holdout_weeks"]:
        return finish("skipped", "not enough labelled live weeks yet")
    last_weeks = sorted(weeks.unique())[-rt["holdout_weeks"]:]
    hold = weeks.isin(last_weeks).to_numpy()
    X_h, y_h = X[hold], y[hold]
    if len(y_h) < rt["min_validation_rows"] or y_h.sum() < 30:
        return finish("skipped", f"holdout has only {len(y_h)} rows ({int(y_h.sum())} readmissions); "
                                 f"{rt['min_validation_rows']} needed", holdout_rows=int(len(y_h)))
    X_l, y_l = X[~hold], y[~hold]

    X_o, y_o = train.load_partition("train")
    X_all = pd.concat([X_o, X_l[X_o.columns]]).astype(X_o.dtypes.to_dict())
    y_all = pd.concat([y_o, y_l])
    w = np.concatenate([np.ones(len(y_o)), np.full(len(y_l), float(rt["recent_weight"]))])

    champion = joblib.load(config.CHAMPION_PATH)
    out = train.train_and_log(
        X_all, y_all, X_h, y_h, run_name=f"retrain-{st.sim_now:%Y-%m-%d}", sample_weight=w,
        tags={"stage": "retrain", "trigger": trigger, "replaces": champ_label},
        data_info={"live_rows": len(y_l), "holdout_rows": len(y_h),
                   "holdout_weeks": f"{min(last_weeks)}-{max(last_weeks)}", "recent_weight": rt["recent_weight"]})
    challenger, new_version = out["model"], out["version"]

    p_a = champion.predict_proba(X_h)[:, 1]
    p_b = challenger.predict_proba(X_h)[:, 1]
    auc_a, auc_b = roc_auc_score(y_h, p_a), roc_auc_score(y_h, p_b)
    br_a, br_b = brier_score_loss(y_h, p_a), brier_score_loss(y_h, p_b)
    lo, hi = paired_bootstrap_gain(y_h, p_a, p_b, rt["bootstrap_resamples"])
    gain = auc_b - auc_a
    facts = dict(challenger_version=config.model_label(new_version), train_rows=int(len(y_all)),
                 holdout_rows=int(len(y_h)), champion_auc=float(auc_a), challenger_auc=float(auc_b),
                 auc_gain=float(gain), gain_ci_low=lo, gain_ci_high=hi,
                 champion_brier=float(br_a), challenger_brier=float(br_b),
                 details={"mlflow_run_id": out["run_id"], "holdout_weeks": [int(k) for k in last_weeks]})

    problems = []
    if gain < rt["min_auc_gain"]:
        problems.append(f"AUC gain {gain:+.4f} is below the required {rt['min_auc_gain']}")
    if lo <= 0:
        problems.append(f"the 95% interval of the gain ({lo:+.4f} to {hi:+.4f}) includes zero")
    if br_b > br_a + rt["max_brier_increase"]:
        problems.append(f"Brier score is worse ({br_b:.4f} vs {br_a:.4f})")
    if problems:
        return finish("rejected", "; ".join(problems), **facts)

    # promote: alias + exported files, then references for monitoring, then tell the API
    previous = {"version": int(meta["version"]), "validation_metrics": meta.get("validation_metrics")}
    train.promote(new_version, challenger, train.evaluate(challenger, X_h, y_h, probs=p_b))
    recent = X_l[weeks[~hold].isin(sorted(weeks.unique())[-12:]).to_numpy()]
    ev.save_reference(config.model_label(new_version), recent[t["input_drift"]["key_features"]].astype(float), p_b)
    note = _reload_live_api()
    _reload_in_process()
    facts["details"]["previous"] = previous
    facts["details"]["api"] = note
    return finish("promoted", f"AUC {auc_a:.4f} -> {auc_b:.4f} (gain {gain:+.4f}, 95% interval "
                              f"{lo:+.4f} to {hi:+.4f}); now serving {config.model_label(new_version)}", **facts)


def rollback(engine=None, log=print) -> dict:
    """Put the model that was champion before the last promotion back in service."""
    engine = engine or db.get_engine()
    with engine.connect() as con:
        row = con.execute(sa.text(
            "SELECT run_id, details FROM mlops.retrain_runs WHERE decision = 'promoted' "
            "ORDER BY run_id DESC LIMIT 1")).first()
    if row is None:
        raise RuntimeError("no promotion to roll back")
    prev = row.details["previous"]
    meta = json.loads(config.CHAMPION_META_PATH.read_text())
    current = config.model_label(meta["version"])
    train.promote(prev["version"], None, prev.get("validation_metrics"))
    _reload_live_api()
    _reload_in_process()
    from src.replay import get_state
    st = get_state(engine)
    _log_run(engine, sim_time=st.sim_now if st else None, trigger="manual", champion_version=current,
             challenger_version=config.model_label(prev["version"]), decision="rolled_back",
             reason=f"restored {config.model_label(prev['version'])}", details={})
    log(f"rolled back: {current} -> {config.model_label(prev['version'])}")
    return {"restored": prev["version"]}


def history(engine=None) -> pd.DataFrame:
    engine = engine or db.get_engine()
    with engine.connect() as con:
        return pd.read_sql_query(sa.text("SELECT * FROM mlops.retrain_runs ORDER BY run_id DESC"), con)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="retrain even without a monitoring alert")
    ap.add_argument("--rollback", action="store_true")
    a = ap.parse_args(argv)
    if a.rollback:
        rollback()
    else:
        retrain(trigger="manual" if a.force else "monitoring_alert", force=a.force)


if __name__ == "__main__":
    main()
