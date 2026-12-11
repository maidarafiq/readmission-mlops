"""Retraining requests. The admin page writes a row here and starts src.retrain_worker as a separate
process, so the page never freezes and a page reload does not lose the work."""
import subprocess
import sys

import sqlalchemy as sa

from src import config

STALE_MINUTES = 90


def _expire_stale(engine):
    with engine.begin() as con:
        con.execute(sa.text(
            "UPDATE mlops.retrain_jobs SET status = 'failed', finished_at = now(), "
            "result_message = 'the job stopped without finishing (worker was interrupted)' "
            "WHERE status IN ('queued', 'running') "
            "AND requested_at < now() - make_interval(mins => :m)"), {"m": STALE_MINUTES})


def active_job(engine):
    _expire_stale(engine)
    with engine.connect() as con:
        return con.execute(sa.text(
            "SELECT * FROM mlops.retrain_jobs WHERE status IN ('queued', 'running') "
            "ORDER BY job_id DESC LIMIT 1")).mappings().first()


def request_retraining(engine, username: str, reason: str, trigger_type: str) -> int:
    """Queue a job and start the worker. Raises if one is already active."""
    if active_job(engine):
        raise RuntimeError("a retraining job is already running")
    with engine.begin() as con:
        job_id = con.execute(sa.text(
            "INSERT INTO mlops.retrain_jobs (requested_by, trigger_type, reason) "
            "VALUES (:u, :t, :r) RETURNING job_id"),
            {"u": username, "t": trigger_type, "r": reason.strip()}).scalar()
    subprocess.Popen([sys.executable, "-m", "src.retrain_worker", str(job_id)], cwd=str(config.ROOT),
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    return job_id


def get_job(engine, job_id: int):
    with engine.connect() as con:
        return con.execute(sa.text("SELECT * FROM mlops.retrain_jobs WHERE job_id = :j"),
                           {"j": job_id}).mappings().first()


def recent_jobs(engine, n: int = 10):
    import pandas as pd
    with engine.connect() as con:
        return pd.read_sql_query(sa.text(
            "SELECT job_id, requested_at, requested_by, trigger_type, reason, status, decision, "
            "result_message, finished_at FROM mlops.retrain_jobs ORDER BY job_id DESC LIMIT :n"), con, params={"n": n})
