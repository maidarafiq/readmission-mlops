"""Readmission risk dashboard: for discharge planners (pages 1-2) and the MLOps team (pages 3-4).

    streamlit run dashboard/app.py

Pages
    Patient risk    who to call first, and why
    Ward overview   how many patients are in each risk band, week by week
    Model health    every monitored metric against its warning and alert lines
    MLOps control   run the simulated weeks, retrain, promote or reject, roll back
"""
import hmac
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import sqlalchemy as sa
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, db                                   # noqa: E402
from src.monitoring import evaluate as ev                     # noqa: E402
from src.monitoring.thresholds import load_thresholds         # noqa: E402

API_URL = os.getenv("API_URL", "http://localhost:8000")
API_KEY = os.getenv("DASHBOARD_API_KEY", os.getenv("API_KEYS", "").split(",")[0].strip())
ADMIN_KEY = os.getenv("ADMIN_API_KEY", "")
PASSWORD = os.getenv("DASHBOARD_PASSWORD", "")

st.set_page_config(page_title="Readmission risk", page_icon=None, layout="wide")

COLORS = {"ok": "#2e7d32", "warn": "#b26a00", "alert": "#b3261e", "insufficient_data": "#6b7280"}
LABEL = {"ok": "Healthy", "warn": "Warning", "alert": "Alert", "insufficient_data": "Not enough data yet"}
BAND_ORDER = ["high", "medium", "low"]
BAND_COLOR = alt.Scale(domain=BAND_ORDER, range=["#b3261e", "#d99a00", "#5b8def"])


# ----------------------------------------------------------------- access control
def gate():
    if st.session_state.get("ok"):
        return
    if not PASSWORD:
        st.error("The dashboard has no password set. Set DASHBOARD_PASSWORD and restart it.")
        st.stop()
    st.title("Readmission risk")
    pw = st.text_input("Password", type="password")
    if pw and hmac.compare_digest(pw.encode(), PASSWORD.encode()):
        st.session_state["ok"] = True
        st.rerun()
    elif pw:
        st.error("Wrong password.")
    st.stop()


gate()


# ----------------------------------------------------------------- data access
@st.cache_resource
def engine():
    return db.get_engine()


def q(sql, **params):
    with engine().connect() as con:
        return pd.read_sql_query(sa.text(sql), con, params=params)


def replay_state():
    from src.replay import get_state
    return get_state(engine())


def live_version():
    try:
        return config.model_label(__import__("json").loads(config.CHAMPION_META_PATH.read_text())["version"])
    except Exception:
        return "unknown"


# ----------------------------------------------------------------- pages
def page_patients():
    st.header("Patient risk")
    st.caption("Patients scored most recently, highest risk first. Pick one to see what drives the score.")
    lab = q("SELECT max(predicted_at) AS t FROM mlops.prediction_log WHERE status = 'ok'")["t"][0]
    if pd.isna(lab):
        st.info("No patients have been scored yet. Go to MLOps control and run a simulated week.")
        return
    df = q("""SELECT encounter_id, predicted_at, risk_score::float AS risk, risk_band AS band,
                     model_version, top_reasons
              FROM mlops.prediction_log
              WHERE status = 'ok' AND predicted_at > :t - interval '7 days'
              ORDER BY risk_score DESC LIMIT 300""", t=lab.to_pydatetime())
    c1, c2 = st.columns([3, 2])
    with c1:
        shown = df[["encounter_id", "risk", "band", "model_version"]].copy()
        shown["risk"] = (shown["risk"] * 100).round(1)
        shown.columns = ["Encounter", "Risk %", "Band", "Model"]
        sel = st.dataframe(shown, hide_index=True, width="stretch", height=420,
                           on_select="rerun", selection_mode="single-row")
    with c2:
        rows = sel.selection.rows if sel else []
        if rows:
            r = df.iloc[rows[0]]
            st.metric("30-day readmission risk", f"{r['risk']:.1%}")
            st.write(f"Risk band: **{r['band']}**  |  scored by model {r['model_version']}")
            st.markdown("**Main reasons**")
            for x in (r["top_reasons"] or []):
                arrow = "raises" if x.get("impact", 0) > 0 else "lowers"
                st.write(f"- {x.get('feature')} ({x.get('value', '')}): {arrow} risk")
        else:
            st.info("Select a row to see the reasons.")
    with st.expander("Look up any encounter"):
        eid = st.text_input("Encounter ID")
        if st.button("Score") and eid:
            try:
                r = requests.post(f"{API_URL}/predict", json={"encounter_id": eid},
                                  headers={"X-API-Key": API_KEY}, timeout=15)
                if r.ok:
                    o = r.json()
                    st.metric("Risk", f"{o['readmission_probability']:.1%}")
                    st.write(f"Band: **{o['risk_band']}**, model {o['model_version']}")
                    for x in o.get("top_reasons", []):
                        st.write(f"- {x['feature']}: {'raises' if x['impact'] > 0 else 'lowers'} risk")
                else:
                    st.error(f"The API answered {r.status_code}: {r.text[:200]}")
            except requests.RequestException as e:
                st.error(f"Could not reach the API at {API_URL}: {e}")


def page_ward():
    st.header("Ward overview")
    df = q("""SELECT date_trunc('week', predicted_at) AS week, risk_band AS band, count(*) AS n
              FROM mlops.prediction_log WHERE status = 'ok' GROUP BY 1, 2 ORDER BY 1""")
    if df.empty:
        st.info("Nothing to show yet.")
        return
    df["week"] = pd.to_datetime(df["week"]).dt.tz_localize(None)
    last = df[df.week == df.week.max()].set_index("band")["n"]
    total = int(last.sum())
    a, b, c, d = st.columns(4)
    a.metric("Discharges this week", total)
    b.metric("High risk", int(last.get("high", 0)), f"{last.get('high', 0) / total:.0%} of week")
    c.metric("Medium risk", int(last.get("medium", 0)))
    d.metric("Low risk", int(last.get("low", 0)))
    st.altair_chart(alt.Chart(df).mark_bar().encode(
        x=alt.X("week:T", title="Week"), y=alt.Y("n:Q", title="Patients", stack="zero"),
        color=alt.Color("band:N", scale=BAND_COLOR, sort=BAND_ORDER, title="Risk band"),
        tooltip=["week:T", "band:N", "n:Q"]).properties(height=320), width="stretch")
    share = df.pivot(index="week", columns="band", values="n").fillna(0)
    share = (share.get("high", 0) / share.sum(axis=1)).rename("High-risk share").reset_index()
    st.markdown("**Share of patients flagged high risk** (a sudden change means the patients, or the model, changed)")
    st.altair_chart(alt.Chart(share).mark_line(point=True, color="#b3261e").encode(
        x="week:T", y=alt.Y("High-risk share:Q", axis=alt.Axis(format="%")),
        tooltip=["week:T", alt.Tooltip("High-risk share:Q", format=".1%")]).properties(height=240),
        width="stretch")


def _line(df, metric, title, fmt, warn=None, alert=None, invert=False):
    d = df[df.metric_name == metric].dropna(subset=["metric_value"])
    if d.empty:
        st.caption(f"{title}: not enough data yet")
        return
    base = alt.Chart(d).mark_line(point=True, color="#2b5fb4").encode(
        x=alt.X("sim_time:T", title=None), y=alt.Y("metric_value:Q", title=title, scale=alt.Scale(zero=False)),
        tooltip=["sim_time:T", alt.Tooltip("metric_value:Q", format=fmt), "model_version:N", "status:N"])
    layers = [base]
    for v, col in ((warn, "#b26a00"), (alert, "#b3261e")):
        if v is not None:
            layers.append(alt.Chart(pd.DataFrame({"y": [v]})).mark_rule(strokeDash=[5, 4], color=col).encode(y="y:Q"))
    # model changes
    ch = d.drop_duplicates("model_version")
    if len(ch) > 1:
        layers.append(alt.Chart(ch.iloc[1:]).mark_rule(color="#6b7280").encode(x="sim_time:T"))
    st.altair_chart(alt.layer(*layers).properties(height=210, title=title), width="stretch")


def page_health():
    st.header("Model health")
    cur = ev.latest_status(engine())
    if not cur:
        st.info("No monitoring results yet. Run a simulated week from MLOps control.")
        return
    rows, overall = cur["rows"], cur["overall"]
    colr = COLORS[overall]
    st.markdown(f"<div style='padding:12px 16px;border-left:6px solid {colr};background:{colr}14;"
                f"border-radius:4px'><b style='color:{colr}'>{LABEL[overall]}</b> &nbsp; as of "
                f"{pd.Timestamp(cur['sim_time']):%d %b %Y} &nbsp;|&nbsp; model {live_version()}</div>",
                unsafe_allow_html=True)
    if rows.get("retrain_trigger", {}).get("metric_value"):
        st.warning("Monitoring recommends retraining. Open MLOps control to run it.")
    names = [("auc", "AUC", ".3f"), ("calibration_gap", "Calibration gap", ".3f"), ("psi_max", "Input drift (PSI)", ".2f"),
             ("prediction_psi", "Prediction drift", ".2f"), ("latency_p95_ms", "Latency p95 (ms)", ".0f"),
             ("error_rate", "Error rate", ".1%"), ("high_risk_share_change", "High-risk share change", ".1%")]
    cols = st.columns(len(names))
    for col, (k, label, fmt) in zip(cols, names):
        r = rows.get(k)
        v = r["metric_value"] if r else None
        col.metric(label, "-" if v is None or pd.isna(v) else format(v, fmt))
        col.markdown(f"<span style='color:{COLORS[r['status']]};font-size:.85rem'>{LABEL[r['status']]}</span>"
                     if r else "", unsafe_allow_html=True)

    df = ev.read_metrics(engine())
    t = load_thresholds()
    left, right = st.columns(2)
    with left:
        _line(df, "auc", "AUC on patients with known outcomes", ".3f",
              rows["auc"]["warn_threshold"], rows["auc"]["alert_threshold"])
        _line(df, "psi_max", "Largest input shift (PSI)", ".2f", t["input_drift"]["psi_warn"], t["input_drift"]["psi_alert"])
        _line(df, "latency_p95_ms", "Latency p95 (ms)", ".0f", t["service"]["latency_p95_ms_warn"], t["service"]["latency_p95_ms_alert"])
    with right:
        _line(df, "calibration_gap", "Calibration gap", ".3f", t["calibration"]["gap_warn"], t["calibration"]["gap_alert"])
        _line(df, "prediction_psi", "Prediction shift (PSI)", ".2f", t["prediction_drift"]["psi_warn"], t["prediction_drift"]["psi_alert"])
        _line(df, "error_rate", "Error rate", ".1%", t["service"]["error_rate_warn"], t["service"]["error_rate_alert"])
    _line(df, "high_risk_share_change", "Business KPI: change in high-risk share", ".1%",
          t["business_kpi"]["high_risk_share_change_warn"], t["business_kpi"]["high_risk_share_change_alert"])
    st.caption("Dashed lines are the warning (amber) and alert (red) limits from thresholds.yaml. "
               "A grey vertical line marks when the live model changed.")

    by = (rows.get("psi_max") or {}).get("details") or {}
    by = by.get("by_feature") if isinstance(by, dict) else None
    if by:
        f = pd.DataFrame({"feature": list(by), "PSI": [v or 0 for v in by.values()]})
        st.markdown("**Which inputs moved** (PSI per feature, latest window)")
        st.altair_chart(alt.Chart(f).mark_bar(color="#2b5fb4").encode(
            x=alt.X("PSI:Q"), y=alt.Y("feature:N", sort="-x", title=None), tooltip=["feature", alt.Tooltip("PSI:Q", format=".3f")]
        ).properties(height=26 * len(f) + 20), width="stretch")


def page_control():
    st.header("MLOps control")
    st.caption("Runs the simulated hospital and the feedback loop: detect, retrain, check, promote or reject.")
    s = replay_state()
    c1, c2, c3 = st.columns(3)
    c1.metric("Simulated date", "not started" if s is None else f"{pd.Timestamp(s.sim_now):%d %b %Y}")
    c2.metric("Week", "-" if s is None else s.week_no)
    c3.metric("Live model", live_version())
    if s is not None:
        st.write(f"Scenario: **{s.scenario}**" + (f" from week {s.from_week}" if s.scenario != "none" else "")
                 + f"  |  data: {s.partition}")

    with st.expander("1. Start a new simulation", expanded=s is None):
        a, b, c = st.columns(3)
        part = a.selectbox("Data", ["future_dev", "future_demo"], help="future_dev is for rehearsal; future_demo for the final demo")
        scen = b.selectbox("What goes wrong", ["none", "early_discharge", "service_issue"],
                           help="early_discharge: patients leave sooner and more come back. service_issue: errors and slow replies.")
        frm = c.number_input("Starting in week", 0, 40, 8)
        if st.button("Start (erases the previous simulation)"):
            from src.replay import init_replay
            init_replay(part, scen, int(frm), engine=engine())
            st.success("Simulation ready.")
            st.rerun()

    with st.expander("2. Run weeks", expanded=s is not None):
        n = st.number_input("Weeks to run", 1, 12, 4)
        if st.button("Run", disabled=s is None):
            from src.replay import run_weeks
            lines = []
            with st.spinner(f"Running {n} week(s)..."):
                run_weeks(int(n), engine=engine(), log=lines.append)
            st.code("\n".join(lines))
            st.rerun()

    with st.expander("3. Retrain and decide", expanded=True):
        st.write("Trains a new model on the live data, tests it on the most recent weeks the model never saw, "
                 "and promotes it only if it is clearly better than the current one.")
        a, b, c = st.columns(3)
        if a.button("Run retraining", disabled=s is None):
            from src.retrain import retrain
            msgs = []
            with st.spinner("Training the challenger (about a minute)..."):
                res = retrain(engine=engine(), trigger="manual", force=True, log=msgs.append)
            (st.success if res["decision"] == "promoted" else st.warning)(msgs[-1])
        if b.button("Roll back to previous model"):
            from src.retrain import rollback
            try:
                rollback(engine=engine(), log=st.write)
            except Exception as e:
                st.error(str(e))
        if c.button("Tell the API to reload"):
            try:
                r = requests.post(f"{API_URL}/admin/reload", headers={"X-Admin-Key": ADMIN_KEY}, timeout=10)
                st.write(r.json() if r.ok else f"HTTP {r.status_code}")
            except requests.RequestException as e:
                st.error(str(e))

    st.subheader("Retraining history")
    h = q("""SELECT run_id AS run, sim_time AS "simulated date", decision, champion_version AS "was live",
                    challenger_version AS challenger, champion_auc AS "old AUC", challenger_auc AS "new AUC",
                    auc_gain AS gain, gain_ci_low AS "gain low", gain_ci_high AS "gain high", reason
             FROM mlops.retrain_runs ORDER BY run_id DESC""")
    st.dataframe(h.round(4), hide_index=True, width="stretch") if len(h) else st.info("No attempts yet.")


PAGES = {"Patient risk": page_patients, "Ward overview": page_ward,
         "Model health": page_health, "MLOps control": page_control}
with st.sidebar:
    st.title("Readmission risk")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.caption(f"Live model: {live_version()}")
    if st.button("Refresh"):
        st.rerun()
PAGES[choice]()
