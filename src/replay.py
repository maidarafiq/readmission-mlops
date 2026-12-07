"""Demo replay: simulate weeks of hospital discharges, with outcomes that arrive 30 days later.

    python -m src.replay init --partition future_dev                       start a fresh replay
    python -m src.replay init --partition future_demo --scenario early_discharge --from-week 6
    python -m src.replay step                                              advance one week
    python -m src.replay step --weeks 4
    python -m src.replay status
    python -m src.replay reset                                             wipe the replay, keep the model

What one simulated week does
  1. Takes the patients discharged that week and scores them with the live champion, through the
     same scoring code as the API (src.api.main.score_frame). Every prediction is written to
     mlops.prediction_log with the time of discharge.
  2. Moves the simulated clock to the end of the week.
  3. Releases the true outcomes of patients discharged 30 or more days ago into
     mlops.label_feedback, which is how the real system learns the answer.
  4. Runs the monitoring checks (src.monitoring.evaluate) and prints a one-line summary.

Scenarios (a deliberate change in the hospital, switched on from a chosen week)
  early_discharge  Hospitals discharge patients earlier: length of stay drops by 40% and
                   readmissions rise among patients with short stays. The model, trained before
                   the change, ranks these patients too low, so input drift, calibration and AUC
                   all move. This is the drift the retraining loop has to fix.
  service_issue    About 6% of requests fail and responses are slower, to show the service alerts.

The scenario is a pure function of the data, so retraining can rebuild exactly what the live
system saw (see live_training_data). In a real hospital the features seen at prediction time
would be stored; here they are recomputed because it is a simulation.
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd
import sqlalchemy as sa

from src import config, db

SOURCE = "demo_replay"
LABEL_SOURCE = "simulated_delay"
PARTITIONS = ("future_dev", "future_demo")
SCENARIOS = ("none", "early_discharge", "service_issue")

# early_discharge: how strongly the hospital change shows up
LOS_FACTOR = 0.6              # length of stay becomes 60% of what it was
SHORT_STAY_DAYS = 3.0         # "short stay" = original length of stay under this
EXTRA_READMIT_SHORT = 0.12    # chance that a short-stay patient who would not have returned does
EXTRA_READMIT_OTHER = 0.02
# service_issue
FAIL_SHARE = 0.06
SLOW_FACTOR = 6.0


# ----------------------------------------------------------------- state
@dataclass
class State:
    partition: str
    start_dt: pd.Timestamp
    sim_now: pd.Timestamp
    week_no: int
    scenario: str
    from_week: int

    @property
    def week_start(self):
        return self.start_dt + timedelta(days=7 * self.week_no)


def _naive(ts):
    return pd.Timestamp(ts).tz_localize(None) if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts)


def _utc(ts):
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def get_state(engine=None) -> State | None:
    engine = engine or db.get_engine()
    with engine.connect() as con:
        r = con.execute(sa.text(
            "SELECT partition, start_dt, sim_now, week_no, scenario, scenario_from_week "
            "FROM mlops.sim_clock WHERE id = 1")).one_or_none()
    if r is None or r.partition is None:
        return None
    return State(r.partition, pd.Timestamp(r.start_dt), pd.Timestamp(r.sim_now), int(r.week_no),
                 r.scenario or "none", int(r.scenario_from_week or 0))


def _save_state(con, st: State):
    con.execute(sa.text(
        "UPDATE mlops.sim_clock SET partition=:p, start_dt=:s, sim_now=:n, week_no=:w, "
        "scenario=:sc, scenario_from_week=:fw, updated_at=now() WHERE id=1"),
        {"p": st.partition, "s": st.start_dt.to_pydatetime(), "n": st.sim_now.to_pydatetime(),
         "w": st.week_no, "sc": st.scenario, "fw": st.from_week})


# ----------------------------------------------------------------- the scenario (pure functions)
def week_of(discharge_dt, start_dt) -> pd.Series:
    """Replay week number (0, 1, 2 ...) of each discharge time."""
    d = pd.to_datetime(pd.Series(discharge_dt))
    return ((d - start_dt) // pd.Timedelta(days=7)).astype(int)


def _u(encounter_id: str, salt: str) -> float:
    """A repeatable pseudo-random number in [0, 1) for one encounter."""
    return (zlib.crc32(f"{salt}:{encounter_id}".encode()) % 100_000) / 100_000


def shift_features(X: pd.DataFrame, weeks: pd.Series, scenario: str, from_week: int) -> pd.DataFrame:
    """Apply the scenario to the features of patients discharged from `from_week` on."""
    if scenario != "early_discharge":
        return X
    X = X.copy()
    hit = (weeks.reindex(X.index) >= from_week).to_numpy()
    X.loc[hit, "los_days"] = X.loc[hit, "los_days"] * LOS_FACTOR
    return X


def shift_labels(labels: pd.Series, los_original: pd.Series, weeks: pd.Series,
                 scenario: str, from_week: int) -> pd.Series:
    """The outcome actually observed, after the scenario's extra readmissions."""
    if scenario != "early_discharge":
        return labels
    out = labels.copy()
    for eid in out.index[(weeks.reindex(out.index) >= from_week).to_numpy() & (out == 0).to_numpy()]:
        q = EXTRA_READMIT_SHORT if los_original[eid] < SHORT_STAY_DAYS else EXTRA_READMIT_OTHER
        if _u(eid, "readmit") < q:
            out[eid] = 1
    return out


# ----------------------------------------------------------------- database helpers
def _discharges(con, partition, t0, t1) -> pd.DataFrame:
    split = config.SPLIT_DB_NAME.get(partition, partition)
    return pd.read_sql_query(sa.text(
        "SELECT encounter_id, discharge_dt, readmit_30d FROM features.encounter_split "
        "WHERE split = :s AND discharge_dt >= :a AND discharge_dt < :b ORDER BY discharge_dt"),
        con, params={"s": split, "a": t0.to_pydatetime(), "b": t1.to_pydatetime()}
    ).set_index("encounter_id")


def _partition_range(con, partition):
    split = config.SPLIT_DB_NAME.get(partition, partition)
    a, b = con.execute(sa.text(
        "SELECT min(discharge_dt), max(discharge_dt) FROM features.encounter_split WHERE split=:s"),
        {"s": split}).one()
    return pd.Timestamp(a), pd.Timestamp(b)


def reset_replay(engine=None):
    """Remove everything the replay created. The model and the real data are untouched."""
    engine = engine or db.get_engine()
    with engine.begin() as con:
        con.execute(sa.text("DELETE FROM mlops.prediction_log WHERE source = :s"), {"s": SOURCE})
        con.execute(sa.text("DELETE FROM mlops.label_feedback WHERE label_source = :s"),
                    {"s": LABEL_SOURCE})
        con.execute(sa.text("DELETE FROM mlops.monitoring_metrics"))
        con.execute(sa.text("DELETE FROM mlops.retrain_runs"))
        con.execute(sa.text(
            "UPDATE mlops.sim_clock SET partition=NULL, start_dt=NULL, week_no=0, scenario=NULL, "
            "scenario_from_week=NULL, sim_now='2022-03-31 00:00:00', updated_at=now() WHERE id=1"))


def init_replay(partition, scenario="none", from_week=0, engine=None) -> State:
    if partition not in PARTITIONS:
        raise ValueError(f"partition must be one of {PARTITIONS}")
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    engine = engine or db.get_engine()
    reset_replay(engine)
    with engine.begin() as con:
        first, _ = _partition_range(con, partition)
        start = first.normalize()
        st = State(partition, start, start, 0, scenario, int(from_week))
        _save_state(con, st)
    return st


# ----------------------------------------------------------------- one week
def _release_labels(engine, st: State) -> int:
    """Hand over the outcomes of patients discharged 30+ days before the simulated 'now'."""
    split = config.SPLIT_DB_NAME.get(st.partition, st.partition)
    cutoff = st.sim_now - timedelta(days=config.LABEL_DELAY_DAYS)
    with engine.connect() as con:
        due = pd.read_sql_query(sa.text("""
            SELECT s.encounter_id, s.discharge_dt, s.readmit_30d, f.los_days
            FROM features.encounter_split s
            JOIN features.encounter_features f USING (encounter_id)
            WHERE s.split = :sp AND s.discharge_dt < :cut
              AND EXISTS (SELECT 1 FROM mlops.prediction_log p
                          WHERE p.encounter_id = s.encounter_id AND p.source = :src)
              AND NOT EXISTS (SELECT 1 FROM mlops.label_feedback l WHERE l.encounter_id = s.encounter_id)
            """), con, params={"sp": split, "cut": cutoff.to_pydatetime(), "src": SOURCE}
        ).set_index("encounter_id")
    if due.empty:
        return 0
    weeks = week_of(due["discharge_dt"], st.start_dt)
    weeks.index = due.index
    y = shift_labels(due["readmit_30d"].astype(int), due["los_days"], weeks, st.scenario, st.from_week)
    rows = [{"e": e, "y": int(y[e]), "t": _utc(due.at[e, "discharge_dt"] + timedelta(days=config.LABEL_DELAY_DAYS)).to_pydatetime(),
             "src": LABEL_SOURCE} for e in due.index]
    with engine.begin() as con:
        con.execute(sa.text(
            "INSERT INTO mlops.label_feedback (encounter_id, readmit_30d, label_source, received_at) "
            "VALUES (:e, :y, :src, :t) ON CONFLICT (encounter_id) DO NOTHING"), rows)
    return len(rows)


def step_week(engine=None, monitor=True, log=print) -> dict:
    """Simulate one week. Returns a summary dict."""
    from src.api import main as api          # imported here so `init`/`status` stay light
    from src.monitoring import evaluate as ev

    engine = engine or db.get_engine()
    st = get_state(engine)
    if st is None:
        raise RuntimeError("no replay is running: start one with  python -m src.replay init --partition future_dev")
    if api.store.model is None:
        api.store.load()
    t0, t1 = st.week_start, st.week_start + timedelta(days=7)
    with engine.connect() as con:
        _, last = _partition_range(con, st.partition)
        batch = _discharges(con, st.partition, t0, t1)
    if t0 > last and batch.empty:
        return {"finished": True, "week": st.week_no}

    n_failed = 0
    if len(batch):
        weeks = week_of(batch["discharge_dt"], st.start_dt)
        weeks.index = batch.index
        X = db.read_features(schema=api.store.schema, ids=list(batch.index))
        X = shift_features(X, weeks, st.scenario, st.from_week)
        when = pd.Series(batch["discharge_dt"].map(_utc), index=batch.index)
        slow = 1.0
        if st.scenario == "service_issue" and st.week_no >= st.from_week:
            failing = [e for e in batch.index if _u(e, "fail") < FAIL_SHARE]
            n_failed = len(failing)
            api.log_rows([api._row(e, api.store.label, "error", SOURCE, when[e], 2000.0,
                                   error="upstream timeout (simulated)") for e in failing])
            X = X.drop(index=failing)
            slow = SLOW_FACTOR
        t_start = time.perf_counter()
        api.score_frame(X, list(X.index), SOURCE, when, t0=t_start,
                        discharge_dts=batch["discharge_dt"], latency_scale=slow)

    st.week_no += 1
    st.sim_now = t1
    with engine.begin() as con:
        _save_state(con, st)
    released = _release_labels(engine, st)

    out = {"finished": False, "week": st.week_no, "sim_now": st.sim_now, "scored": len(batch),
           "failed": n_failed, "labels_released": released, "model": api.store.label}
    if monitor:
        res = ev.evaluate(st.sim_now, engine=engine)
        out["monitoring"] = res
    log(_summary_line(out))
    return out


def _summary_line(o) -> str:
    base = (f"week {o['week']:>2}  {o['sim_now']:%Y-%m-%d}  scored {o['scored']:>4}  "
            f"labels in {o['labels_released']:>4}  model {o['model']}")
    m = o.get("monitoring")
    if not m:
        return base
    v = {r["metric_name"]: r for r in m["rows"]}
    def val(name, fmt):
        r = v.get(name)
        return "  -  " if r is None or r["metric_value"] is None else format(r["metric_value"], fmt)
    return (f"{base}  |  AUC {val('auc', '.3f')}  PSI {val('psi_max', '.2f')}  "
            f"overall {m['overall'].upper()}" + ("  -> RETRAIN" if m["retrain_recommended"] else ""))


def run_weeks(n, engine=None, monitor=True, log=print):
    last = None
    for _ in range(n):
        last = step_week(engine, monitor=monitor, log=log)
        if last.get("finished"):
            log("the replay has reached the end of the partition")
            break
    return last


# ----------------------------------------------------------------- data for retraining
def live_training_data(engine=None, until=None):
    """Features and observed outcomes of replayed patients whose label has arrived.

    Returns (X, y, weeks, discharge_dt). Features are the ones the live system saw, so a model
    trained on them learns from the hospital as it is now, not as it was.
    """
    engine = engine or db.get_engine()
    st = get_state(engine)
    if st is None:
        raise RuntimeError("no replay is running")
    with engine.connect() as con:
        lab = pd.read_sql_query(sa.text("""
            SELECT l.encounter_id, l.readmit_30d AS y, s.discharge_dt
            FROM mlops.label_feedback l JOIN features.encounter_split s USING (encounter_id)
            WHERE l.label_source = :src AND l.received_at <= :now ORDER BY s.discharge_dt
            """), con, params={"src": LABEL_SOURCE, "now": _utc(until or st.sim_now).to_pydatetime()}
        ).set_index("encounter_id")
    if lab.empty:
        return None, None, None, None
    weeks = week_of(lab["discharge_dt"], st.start_dt)
    weeks.index = lab.index
    X = db.read_features(ids=list(lab.index))
    X = shift_features(X, weeks, st.scenario, st.from_week).loc[lab.index]
    return X, lab["y"].astype(int), weeks, lab["discharge_dt"]


# ----------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", help="start a fresh replay (wipes any earlier one)")
    i.add_argument("--partition", choices=PARTITIONS, default="future_dev")
    i.add_argument("--scenario", choices=SCENARIOS, default="none")
    i.add_argument("--from-week", type=int, default=6)
    s = sub.add_parser("step", help="advance the simulation")
    s.add_argument("--weeks", type=int, default=1)
    s.add_argument("--no-monitor", action="store_true")
    sub.add_parser("status")
    sub.add_parser("reset")
    a = ap.parse_args(argv)

    if a.cmd == "init":
        st = init_replay(a.partition, a.scenario, a.from_week)
        extra = f", scenario {st.scenario} from week {st.from_week}" if st.scenario != "none" else ""
        print(f"replay ready: {st.partition} starting {st.start_dt:%Y-%m-%d}{extra}")
    elif a.cmd == "step":
        run_weeks(a.weeks, monitor=not a.no_monitor)
    elif a.cmd == "status":
        st = get_state()
        if st is None:
            print("no replay running")
        else:
            print(f"{st.partition}: week {st.week_no}, simulated date {st.sim_now:%Y-%m-%d}, "
                  f"scenario {st.scenario}" + (f" from week {st.from_week}" if st.scenario != "none" else ""))
    elif a.cmd == "reset":
        reset_replay()
        print("replay wiped")


if __name__ == "__main__":
    main()
