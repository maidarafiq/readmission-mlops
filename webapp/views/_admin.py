"""Shared pieces of the admin pages: readable metric names, status chips, alert events."""
import pandas as pd
import plotly.graph_objects as go

from src import config
from webapp import labels, theme

# name -> (title, number format, what it means, what to do about it)
METRICS = {
    "auc": ("Prediction accuracy (AUC)", ".3f",
            "How well the model separates patients who come back from those who do not. 0.5 is a coin flip; higher is better.",
            "If it keeps falling, retrain the model on recent patients."),
    "calibration_gap": ("Calibration gap", ".3f",
                        "The gap between the average predicted risk and the share of patients who really came back.",
                        "A wide gap means the risk percentages cannot be taken at face value. Retrain or recalibrate."),
    "psi_max": ("Input drift (PSI)", ".2f",
                "How far today's patients differ from the patients the model learned from, on the most-shifted key input. Below 0.10 is stable, above 0.20 is a major shift.",
                "Find which inputs moved (chart below). If the shift is real and lasting, retrain."),
    "prediction_psi": ("Prediction drift (PSI)", ".2f",
                       "How much the spread of risk scores has shifted since training. It needs no outcomes, so it is the earliest warning.",
                       "Check input drift next; retrain if it persists."),
    "latency_p95_ms": ("Response time, slowest 5% (ms)", ".1f",
                       "Predictions this slow or slower happen in 1 of every 20 requests.",
                       "Check server load and the database."),
    "error_rate": ("Error rate", ".1%", "Share of prediction requests that failed.",
                   "Check the service logs and the database connection."),
    "high_risk_share_change": ("Change in high-risk share", ".1%",
                               "How far the share of patients flagged high risk has moved from the training period.",
                               "A jump means the patients or the model behaviour changed. Review drift and accuracy."),
}
ORDER = list(METRICS)
LOWER_IS_WORSE = {"auc"}


def title(metric: str) -> str:
    return METRICS[metric][0] if metric in METRICS else labels.humanize(metric)


def fmt(metric: str, v) -> str:
    if v is None or pd.isna(v):
        return "-"
    return format(v, METRICS[metric][1]) if metric in METRICS else f"{v:.3g}"


def status_chip(status: str) -> str:
    text, colour, sym = theme.STATUS.get(status, theme.STATUS["insufficient_data"])
    return theme.chip(f"{sym} {text}", colour)


def limit_text(metric: str, warn, alert) -> str:
    if warn is None or alert is None or pd.isna(warn) or pd.isna(alert):
        return ""
    word = "below" if metric in LOWER_IS_WORSE else "above"
    return f"Warning {word} {fmt(metric, warn)}, alert {word} {fmt(metric, alert)}"


def active_issues(rows: dict) -> list:
    """Metrics currently in warning or alert, worst first."""
    out = [(k, r) for k, r in rows.items() if k in METRICS and r["status"] in ("warn", "alert")]
    return sorted(out, key=lambda kr: (kr[1]["status"] != "alert", ORDER.index(kr[0])))


def retrain_reason_text(rows: dict) -> str:
    bits = [f"{title(k).lower()} {fmt(k, r['metric_value'])} ({'alert' if r['status'] == 'alert' else 'warning'})"
            for k, r in active_issues(rows)]
    return "Monitoring: " + "; ".join(bits) if bits else ""


def alert_events(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the metric history into events: when a check went into warning or alert, and when it cleared."""
    d = df[df.metric_name.isin(METRICS) & (df.status != "insufficient_data")].sort_values(["metric_name", "sim_time"])
    rows = []
    for name, g in d.groupby("metric_name"):
        prev = "ok"
        for r in g.itertuples():
            if r.status != prev:
                kind = {("ok", "warn"): "Warning raised", ("ok", "alert"): "Alert raised",
                        ("warn", "alert"): "Escalated to alert", ("alert", "warn"): "Eased to warning"}.get(
                    (prev, r.status), "Back to normal")
                lim = r.alert_threshold if r.status == "alert" else r.warn_threshold
                rows.append({"time": r.sim_time, "event": kind, "severity": r.status, "metric": name,
                             "check": title(name), "value": fmt(name, r.metric_value),
                             "limit": fmt(name, lim) if lim is not None and not pd.isna(lim) else "",
                             "model": r.model_version})
                prev = r.status
    return pd.DataFrame(rows).sort_values("time", ascending=False) if rows else pd.DataFrame(
        columns=["time", "event", "severity", "metric", "check", "value", "limit", "model"])


def trend_chart(df: pd.DataFrame, metric: str, height=300):
    d = df[(df.metric_name == metric)].dropna(subset=["metric_value"])
    if d.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["sim_time"], y=d["metric_value"], mode="lines+markers", name=title(metric),
        line=dict(color=theme.DARK, width=2.5), marker=dict(size=7, line=dict(color="#fff", width=1.5)),
        customdata=d[["model_version", "status"]], hovertemplate="%{x|%d %b %Y}<br>" + title(metric) +
        ": %{y}<br>Model %{customdata[0]}<extra></extra>"))
    last = d.iloc[-1]
    for val, colour, name in ((last.warn_threshold, "#b7791f", "warning limit"), (last.alert_threshold, "#c0392b", "alert limit")):
        if val is not None and not pd.isna(val):
            fig.add_hline(y=float(val), line_dash="dash", line_color=colour, line_width=1.5,
                          annotation_text=name, annotation_position="top left", annotation_font_color=colour)
    changes = d.drop_duplicates("model_version")
    for r in changes.iloc[1:].itertuples():
        fig.add_vline(x=r.sim_time, line_color=theme.MUTED, line_width=1, opacity=.6,
                      annotation_text=f"model {r.model_version}", annotation_font_size=11)
    fig.update_yaxes(tickformat=".1%" if METRICS.get(metric, ("", ""))[1] == ".1%" else None)
    fig.update_xaxes(title="Simulated date")
    return theme.style_fig(fig, height=height, title=title(metric), legend=False)
