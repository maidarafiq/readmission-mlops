"""Simulation: replay the hospital week by week so the monitoring has something to watch. Admin only."""
import json

import pandas as pd
import streamlit as st

from src import config
from webapp import auth, data, theme

DATA_NAMES = {"future_dev": "Rehearsal patients (future_dev)", "future_demo": "Demo patients (future_demo)"}
SCENARIOS = {"none": "Nothing changes (normal operation)",
             "early_discharge": "Patients are sent home earlier, more of them return",
             "service_issue": "Service problems: failed requests and slow replies"}


def _sync_api_model():
    """The scorer used by the replay keeps its own copy of the model. Refresh it after a promotion."""
    from src.api import main as api
    live = json.loads(config.CHAMPION_META_PATH.read_text())["version"]
    if api.store.model is None or api.store.meta.get("version") != live:
        api.store.load()


def render():
    auth.require_role("admin")
    from src.replay import get_state, init_replay, reset_replay, step_week
    theme.page_header("Simulation", "Replay the hospital week by week. Each week is scored, outcomes arrive 30 days "
                                    "after discharge, and the monitoring checks run.")
    eng = data.engine()
    s = get_state(eng)
    a, b, c, d = st.columns(4)
    a.metric("Simulated date", "not started" if s is None else f"{pd.Timestamp(s.sim_now):%d %b %Y}")
    b.metric("Week", "-" if s is None else s.week_no)
    c.metric("Live model", data.live_label())
    d.metric("Data", "-" if s is None else DATA_NAMES.get(s.partition, s.partition).split(" (")[0])
    if s is not None:
        st.caption(f"Scenario: {SCENARIOS.get(s.scenario, s.scenario)}"
                   + (f", starting in week {s.from_week}" if s.scenario != "none" else ""))

    with st.expander("1. Start a new simulation", expanded=s is None):
        x, y, z = st.columns(3)
        part = x.selectbox("Patients to replay", list(DATA_NAMES), format_func=DATA_NAMES.get,
                           help="Use the rehearsal patients while building. Keep the demo patients for the real demo.")
        scen = y.selectbox("What goes wrong", list(SCENARIOS), index=1, format_func=SCENARIOS.get)
        frm = z.number_input("Problem starts in week", 0, 40, 8 if part == "future_dev" else 1)
        if part == "future_demo":
            st.warning("Retraining on the demo patients before the real demo would let the model see them early. "
                       "Rehearse on the rehearsal patients.")
        sure = st.checkbox("I understand this erases the previous simulation's logs and monitoring results")
        if st.button("Start simulation", type="primary", disabled=not sure):
            init_replay(part, scen, int(frm), engine=eng)
            st.success("Simulation ready. Run some weeks below.")
            st.rerun()

    with st.expander("2. Run weeks", expanded=s is not None):
        n = st.number_input("Weeks to run", 1, 12, 4)
        if st.button("Run", type="primary", disabled=s is None):
            _sync_api_model()
            bar = st.progress(0.0, text="Starting...")
            lines = []
            for i in range(int(n)):
                out = step_week(eng, log=lines.append)
                if out.get("finished"):
                    st.info("The simulation reached the end of the data.")
                    break
                bar.progress((i + 1) / int(n), text=lines[-1][:110] if lines else "")
            bar.empty()
            st.session_state["sim_log"] = lines
            st.rerun()
        lines = st.session_state.get("sim_log")
        if lines:
            st.markdown("**Last run**")
            st.code("\n".join(lines), language=None)

    if s is not None and st.button("Reset simulation (keeps the model)"):
        reset_replay(eng)
        st.session_state.pop("sim_log", None)
        st.rerun()
