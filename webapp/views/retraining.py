"""Retraining: why it is needed, start it, follow it, and undo it. Admin only."""
import json

import pandas as pd
import plotly.graph_objects as go
import sqlalchemy as sa
import streamlit as st

from src import config
from src.monitoring import evaluate as ev
from src.monitoring.thresholds import load_thresholds
from webapp import auth, data, jobs, scoring, theme
from webapp.views import _admin as adm


def _why(rows):
    st.subheader("1. Why retrain?")
    issues = adm.active_issues(rows) if rows else []
    trigger = bool(rows and rows.get("retrain_trigger", {}).get("metric_value"))
    if trigger:
        theme.banner("<b>Monitoring recommends retraining.</b> At least one alert is serious enough to call for it.", "#c0392b")
    elif issues:
        theme.banner("<b>There are warnings, but monitoring does not require retraining yet.</b>", "#b7791f")
    else:
        theme.banner("<b>No alert calls for retraining right now.</b> You can still retrain on purpose, with a reason.", theme.GREEN)
    for k, r in issues:
        st.markdown(f"- {adm.status_chip(r['status'])} **{adm.title(k)}** is {adm.fmt(k, r['metric_value'])}. "
                    f"{adm.limit_text(k, r['warn_threshold'], r['alert_threshold'])}.", unsafe_allow_html=True)
    return trigger


def _rules():
    rt = load_thresholds()["retraining"]
    with st.expander("How the new model is judged before it replaces the live one"):
        st.markdown(
            f"- It learns from the original training patients plus the live patients whose outcomes are known "
            f"(each live patient counts {rt['recent_weight']} times as much).\n"
            f"- It is tested on the most recent {rt['holdout_weeks']} weeks of live patients that it never saw, "
            f"and compared with the live model on exactly the same patients.\n"
            f"- It replaces the live model only if accuracy (AUC) improves by at least {rt['min_auc_gain']}, "
            f"the improvement holds in a 95% confidence check, and calibration is not worse.\n"
            f"- Otherwise it is rejected and the live model stays. Every attempt is recorded below.")


def _status_block(job_id):
    """Live view of one job. Refreshes itself every few seconds while the job runs."""
    j = jobs.get_job(data.engine(), job_id)
    if j is None:
        return
    running = j["status"] in ("queued", "running")
    colour = {"queued": theme.MUTED, "running": "#b7791f", "done": theme.GREEN, "failed": "#c0392b"}[j["status"]]
    label = {"queued": "Waiting to start", "running": "Training in progress", "done": "Finished", "failed": "Failed"}[j["status"]]
    st.markdown(f"**Job {j['job_id']}** {theme.chip(label, colour)} requested by {j['requested_by']}", unsafe_allow_html=True)
    if running:
        st.progress(0.5, text="Training the new model and testing it on recent patients (about a minute or two)...")
    elif j["status"] == "done":
        verdict = {"promoted": "The new model was better and is now live.", "rejected": "The new model was not clearly better. "
                   "The live model stays.", "skipped": "Retraining was skipped."}.get(j["decision"], "")
        theme.banner(f"<b>{verdict}</b><br>{j['result_message'] or ''}", theme.GREEN if j["decision"] == "promoted" else "#b7791f")
    else:
        theme.banner(f"<b>The job failed.</b><br>{j['result_message'] or ''}", "#c0392b")
    with st.expander("Progress log", expanded=running):
        st.code((j["log"] or "(nothing yet)")[-3000:], language=None)
    return running


def _watch(job_id):
    @st.fragment(run_every=3)
    def live():
        running = _status_block(job_id)
        if running is False:                       # finished: refresh the whole page once
            st.session_state.pop("watch_job", None)
            data.clear_caches()
            st.rerun()
    live()


def _history():
    st.subheader("3. Model versions and results")
    h = data.q("""SELECT run_id, created_at, trigger, champion_version AS old_model, challenger_version AS new_model,
                         champion_auc, challenger_auc, auc_gain, decision, reason
                  FROM mlops.retrain_runs ORDER BY run_id DESC""")
    if h.empty:
        st.info("No retraining attempts yet.")
        return
    t = h[h.decision.isin(["promoted", "rejected"]) & h["champion_auc"].notna()].sort_values("run_id")
    if not t.empty:
        fig = go.Figure()
        x = [f"{r.new_model} ({r.decision})" for r in t.itertuples()]
        fig.add_bar(name="Live model", x=x, y=t["champion_auc"], marker_color=theme.LIGHT)
        fig.add_bar(name="New model", x=x, y=t["challenger_auc"], marker_color=theme.DARK)
        fig.update_layout(barmode="group", bargap=0.3)
        lo = float(min(t["champion_auc"].min(), t["challenger_auc"].min())) - 0.02
        fig.update_yaxes(range=[max(0.5, lo), None], title="AUC")
        theme.show(theme.style_fig(fig, height=320, title="Each attempt: live model vs new model"))
    show = pd.DataFrame({
        "Date": pd.to_datetime(h["created_at"]).dt.strftime("%d %b %Y %H:%M"), "Started by": h["trigger"].map(
            {"monitoring_alert": "Monitoring alert", "manual": "Administrator", "scheduled": "Schedule"}).fillna(h["trigger"]),
        "Outcome": h["decision"].str.replace("_", " ").str.capitalize(), "Old model": h["old_model"], "New model": h["new_model"],
        "Old AUC": h["champion_auc"].round(4), "New AUC": h["challenger_auc"].round(4), "Gain": h["auc_gain"].round(4),
        "Reason": h["reason"]})
    st.dataframe(show, hide_index=True, width="stretch")


def _rollback(user):
    with st.expander("Undo the last promotion (roll back)"):
        st.write("Puts the model that was live before the last promotion back in service and re-scores the stored patients.")
        sure = st.checkbox("I want to roll back the live model")
        if st.button("Roll back", disabled=not sure):
            from src.retrain import rollback
            try:
                with st.spinner("Rolling back and re-scoring patients..."):
                    res = rollback(engine=data.engine(), log=lambda m: None)
                    model, meta = data.live_model()
                    scoring.score_all(data.engine(), model, meta, log=lambda m: None)
                    data.clear_caches()
                st.success(f"Model {config.model_label(res['restored'])} is live again.")
            except Exception as e:
                st.error(str(e))


def render():
    user = auth.require_role("admin")
    from src.replay import get_state
    theme.page_header("Retraining", "Review why the model needs updating, run retraining, and check the outcome.")
    eng = data.engine()
    cur = ev.latest_status(eng)
    rows = cur["rows"] if cur else {}
    trigger = _why(rows)
    _rules()

    st.subheader("2. Retrain the model")
    active = jobs.active_job(eng)
    watch = st.session_state.get("watch_job") or (active["job_id"] if active else None)
    state = get_state(eng)
    if state is None:
        st.warning("No simulation is running, so there is no live data to learn from. Start one on the Simulation page.")
    default_reason = adm.retrain_reason_text(rows) if (trigger or rows) else ""
    reason = st.text_area("Reason for retraining (saved with the job)", value=default_reason, height=90,
                          help="Filled in from the current alerts. Edit it if you want to add detail.")
    if not trigger:
        st.caption("No alert currently requires retraining. This will be recorded as a manual decision.")
    ok = state is not None and not active and len(reason.strip()) >= 10
    if st.button("Retrain model now", type="primary", disabled=not ok,
                 help="Starts the training code on the server. You can watch its progress below."):
        try:
            jid = jobs.request_retraining(eng, user["username"], reason, "monitoring_alert" if trigger else "manual")
            st.session_state["watch_job"] = jid
            st.rerun()
        except RuntimeError as e:
            st.error(str(e))
    if len(reason.strip()) < 10:
        st.caption("Please give a reason (at least a short sentence).")
    if watch:
        _watch(watch)
    else:
        last = jobs.recent_jobs(eng, 1)
        if len(last):
            st.caption("Most recent job:")
            _status_block(int(last.job_id[0]))
    _history()
    _rollback(user)
    with st.expander("Retraining jobs"):
        j = jobs.recent_jobs(eng, 15)
        st.dataframe(j.rename(columns={"job_id": "Job", "requested_at": "Requested", "requested_by": "By", "trigger_type": "Type",
                                       "reason": "Reason", "status": "Status", "decision": "Outcome",
                                       "result_message": "Result", "finished_at": "Finished"}),
                     hide_index=True, width="stretch")
