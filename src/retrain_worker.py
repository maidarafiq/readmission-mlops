"""Runs one retraining job requested from the admin page.

    python -m src.retrain_worker <job_id>

It runs the same retrain() the command line uses (train a challenger, test it on recent unseen
patients, promote it only if clearly better), writes progress to mlops.retrain_jobs while it works,
and re-scores the stored patient scores when a new model was promoted.
"""
import json
import os
import sys
import traceback

import sqlalchemy as sa

from src import config, db


def _update(engine, job_id, **cols):
    sets = ", ".join(f"{k} = :{k}" for k in cols)
    with engine.begin() as con:
        con.execute(sa.text(f"UPDATE mlops.retrain_jobs SET {sets} WHERE job_id = :job_id"),
                    {**cols, "job_id": job_id})


def run(job_id: int, engine=None, retrain_fn=None) -> dict:
    engine = engine or db.get_engine()
    with engine.connect() as con:
        job = con.execute(sa.text("SELECT * FROM mlops.retrain_jobs WHERE job_id = :j"),
                          {"j": job_id}).mappings().first()
    if job is None:
        raise SystemExit(f"no job {job_id}")
    _update(engine, job_id, status="running", pid=os.getpid())
    with engine.begin() as con:
        con.execute(sa.text("UPDATE mlops.retrain_jobs SET started_at = now() WHERE job_id = :j"), {"j": job_id})

    def log(msg):
        with engine.begin() as con:
            con.execute(sa.text("UPDATE mlops.retrain_jobs SET log = log || :m || E'\\n' WHERE job_id = :j"),
                        {"m": str(msg), "j": job_id})

    try:
        if retrain_fn is None:
            from src.retrain import retrain as retrain_fn
        log(f"requested by {job['requested_by']}: {job['reason']}")
        res = retrain_fn(engine=engine, trigger=job["trigger_type"], force=True, log=log)
        if res["decision"] == "promoted":
            log("new model promoted: updating the stored patient scores")
            import joblib
            from webapp import scoring
            meta = json.loads(config.CHAMPION_META_PATH.read_text())
            scoring.score_all(engine, joblib.load(config.CHAMPION_PATH), meta, log=log)
        _update(engine, job_id, status="done", decision=res["decision"], result_message=res["reason"])
        with engine.begin() as con:
            con.execute(sa.text("UPDATE mlops.retrain_jobs SET finished_at = now() WHERE job_id = :j"), {"j": job_id})
        return res
    except Exception as e:                                   # report the failure instead of hanging
        log("FAILED: " + traceback.format_exc()[-1500:])
        _update(engine, job_id, status="failed", result_message=f"{type(e).__name__}: {e}"[:500])
        with engine.begin() as con:
            con.execute(sa.text("UPDATE mlops.retrain_jobs SET finished_at = now() WHERE job_id = :j"), {"j": job_id})
        return {"decision": "failed", "reason": str(e)}


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        sys.exit("usage: python -m src.retrain_worker <job_id>")
    run(int(sys.argv[1]))
