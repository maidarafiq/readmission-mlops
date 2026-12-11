"""Alerts: what needs attention now, and the history of warnings and alerts. Admin only."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.monitoring import evaluate as ev
from webapp import auth, data, theme
from webapp.views import _admin as adm


def _timeline(df):
    d = df[df.metric_name.isin(adm.METRICS) & (df.status != "insufficient_data")]
    if d.empty:
        return None
    style = {"ok": (theme.LIGHT, "circle", 8), "warn": ("#b7791f", "triangle-up", 12), "alert": ("#c0392b", "x", 12)}
    fig = go.Figure()
    for status, (colour, symbol, size) in style.items():
        s = d[d.status == status]
        if s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=s["sim_time"], y=[adm.title(m) for m in s["metric_name"]], mode="markers", name=theme.STATUS[status][0],
            marker=dict(color=colour, symbol=symbol, size=size, line=dict(color=colour, width=2)),
            customdata=[adm.fmt(m, v) for m, v in zip(s["metric_name"], s["metric_value"])],
            hovertemplate="%{x|%d %b %Y}<br>%{y}: %{customdata}<extra>" + theme.STATUS[status][0] + "</extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Simulated date")
    return theme.style_fig(fig, height=360, title="Status of every check over time")


def render():
    auth.require_role("admin")
    theme.page_header("Alerts", "What needs attention now, and what has happened before.")
    eng = data.engine()
    cur = ev.latest_status(eng)

    a, b = st.columns([3, 1])
    with b:
        if st.button("Run monitoring check now", width="stretch",
                     help="Checks accuracy, drift, service health and the high-risk share as of the simulated date."):
            from src.replay import get_state
            state = get_state(eng)
            if state is None:
                st.error("No simulation is running. Start one on the Simulation page first.")
            else:
                with st.spinner("Running the checks..."):
                    ev.evaluate(state.sim_now, engine=eng)
                st.rerun()
    if not cur:
        st.info("No monitoring results yet. Open **Simulation** and run a few weeks.")
        return
    rows = cur["rows"]
    issues = adm.active_issues(rows)
    with a:
        if not issues:
            theme.banner(f"<b style='color:{theme.GREEN}'>✔ All checks are within their limits</b> as of "
                         f"{pd.Timestamp(cur['sim_time']):%d %b %Y}.", theme.GREEN)
        else:
            theme.banner(f"<b>{len(issues)} check(s) need attention</b> as of {pd.Timestamp(cur['sim_time']):%d %b %Y}.",
                         "#c0392b" if any(r['status'] == 'alert' for _, r in issues) else "#b7791f")
    if rows.get("retrain_trigger", {}).get("metric_value"):
        st.warning("Retraining is recommended. Open **Retraining** to review the reasons and start it.")

    for k, r in issues:
        colour = theme.STATUS[r["status"]][1]
        st.markdown(
            f"<div class='card' style='border-left:6px solid {colour};margin-bottom:10px'>"
            f"{adm.status_chip(r['status'])} &nbsp; <b>{adm.METRICS[k][0]}</b>: {adm.fmt(k, r['metric_value'])}"
            f"<div class='small'>{adm.limit_text(k, r['warn_threshold'], r['alert_threshold'])}</div>"
            f"<p style='margin:8px 0 2px'>{adm.METRICS[k][2]}</p>"
            f"<p style='margin:0'><b>Suggested action:</b> {adm.METRICS[k][3]}</p></div>", unsafe_allow_html=True)

    df = ev.read_metrics(eng)
    fig = _timeline(df)
    if fig:
        theme.show(fig)
    st.subheader("Alert history")
    ev_df = adm.alert_events(df)
    sev = st.multiselect("Show", ["alert", "warn", "ok"], default=["alert", "warn", "ok"],
                         format_func=lambda s: {"alert": "Alerts", "warn": "Warnings", "ok": "Back to normal"}[s])
    ev_df = ev_df[ev_df.severity.isin(sev)]
    if ev_df.empty:
        st.caption("No events yet.")
    else:
        show = ev_df.assign(When=ev_df["time"].dt.strftime("%d %b %Y")).rename(
            columns={"event": "Event", "check": "Check", "value": "Value", "limit": "Limit", "model": "Model"})
        st.dataframe(show[["When", "Event", "Check", "Value", "Limit", "Model"]], hide_index=True, width="stretch", height=320)
