"""Model health: every monitored check against its limits, over time. Admin only."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.monitoring import evaluate as ev
from webapp import auth, data, labels, theme
from webapp.views import _admin as adm


def _tile(metric, row):
    v = row["metric_value"] if row else None
    status = row["status"] if row else "insufficient_data"
    colour = theme.STATUS[status][1]
    lim = adm.limit_text(metric, row["warn_threshold"], row["alert_threshold"]) if row else ""
    st.markdown(
        f"<div class='card' style='border-top:5px solid {colour};min-height:150px'>"
        f"<div class='small'>{adm.title(metric)}</div>"
        f"<div style='font-size:2rem;font-weight:700;color:{theme.DARK}'>{adm.fmt(metric, v)}</div>"
        f"{adm.status_chip(status)}<div class='small' style='margin-top:6px'>{lim}</div></div>",
        unsafe_allow_html=True)


def _drift_by_input(rows):
    det = (rows.get("psi_max") or {}).get("details")
    by = det.get("by_feature") if isinstance(det, dict) else None
    if not by:
        return None
    d = pd.DataFrame({"feature": list(by), "psi": [v or 0 for v in by.values()]})
    d["name"] = d["feature"].map(labels.humanize)
    d = d.sort_values("psi")
    t = ev.load_thresholds()["input_drift"] if hasattr(ev, "load_thresholds") else {"psi_warn": .1, "psi_alert": .2}
    fig = go.Figure(go.Bar(x=d["psi"], y=d["name"], orientation="h",
                           marker_color=["#c0392b" if v >= t["psi_alert"] else "#b7791f" if v >= t["psi_warn"] else theme.GREEN
                                         for v in d["psi"]],
                           hovertemplate="%{y}<br>shift score %{x:.2f}<extra></extra>"))
    fig.add_vline(x=t["psi_warn"], line_dash="dash", line_color="#b7791f")
    fig.add_vline(x=t["psi_alert"], line_dash="dash", line_color="#c0392b")
    fig.update_xaxes(title="Shift score (PSI): dashed lines are the warning and alert limits")
    return theme.style_fig(fig, height=max(260, 40 * len(d) + 80), title="Which inputs have moved", legend=False)


def render():
    auth.require_role("admin")
    theme.page_header("Model health", "Every monitored check, measured against its warning and alert limits.")
    cur = ev.latest_status(data.engine())
    model, meta = data.live_model()
    if not cur:
        st.info("No monitoring results yet. Open **Simulation** and run a few weeks, or open **Alerts** and run a check.")
        _model_card(meta)
        return
    rows, overall = cur["rows"], cur["overall"]
    text, colour, sym = theme.STATUS[overall]
    n_bad = len(adm.active_issues(rows))
    theme.banner(f"<b style='color:{colour}'>{sym} {text}</b> &nbsp;|&nbsp; as of {pd.Timestamp(cur['sim_time']):%d %b %Y} "
                 f"&nbsp;|&nbsp; model {data.live_label()} &nbsp;|&nbsp; {n_bad} check(s) need attention", colour)
    if rows.get("retrain_trigger", {}).get("metric_value"):
        st.warning("Monitoring recommends retraining the model. Open **Retraining** to review the reasons and start it.")

    names = adm.ORDER
    for chunk in (names[:4], names[4:]):
        cols = st.columns(4)
        for col, m in zip(cols, chunk):
            with col:
                _tile(m, rows.get(m))
    df = ev.read_metrics(data.engine())

    st.subheader("Trends")
    st.caption("Dashed lines are the limits. A grey vertical line marks when the live model changed.")
    pairs = [("auc", "calibration_gap"), ("psi_max", "prediction_psi"), ("latency_p95_ms", "error_rate"),
             ("high_risk_share_change", None)]
    for a, b in pairs:
        c1, c2 = st.columns(2)
        for col, m in ((c1, a), (c2, b)):
            if m is None:
                continue
            fig = adm.trend_chart(df, m)
            with col:
                theme.show(fig) if fig else st.caption(f"{adm.title(m)}: not enough data yet")
    fig = _drift_by_input(rows)
    if fig:
        theme.show(fig)
    st.divider()
    _model_card(meta)


def _model_card(meta):
    st.subheader("Live model")
    v = (meta.get("validation_metrics") or {})
    a, b, c, d = st.columns(4)
    a.metric("Version", config.model_label(meta["version"]))
    b.metric("Accuracy when it went live (AUC)", f"{v['roc_auc']:.4f}" if "roc_auc" in v else "-")
    c.metric("Follow-up threshold", f"{meta.get('threshold', config.CLASSIFICATION_THRESHOLD):.0%}")
    d.metric("Model inputs", f"{meta.get('n_features', '-')}")
    if meta.get("promoted_at"):
        st.caption(f"Put into service: {meta['promoted_at']}")
