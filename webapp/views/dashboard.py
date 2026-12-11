"""Hospital dashboard: risk across all stored patients, with filters. Visible to staff and admin."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config
from webapp import auth, data, labels, scoring, theme

BANDS = theme.BAND_ORDER


def _refresh_scores_button(label="Score all patients now"):
    if st.button(label, type="primary"):
        with st.spinner("Scoring every reserved patient with the live model (about a minute)..."):
            model, meta = data.live_model()
            scoring.score_all(data.engine(), model, meta, log=lambda m: None)
            data.clear_caches()
        st.rerun()


def _filters(df: pd.DataFrame) -> pd.DataFrame:
    n = st.session_state.get("dash_reset", 0)
    k = lambda name: f"dash_{name}_{n}"                         # new keys = filters back to default
    with st.expander("Filters", expanded=True):
        a, b, c = st.columns([1.4, 1.6, 1.2])
        dmin, dmax = df.discharge_dt.min().date(), df.discharge_dt.max().date()
        dr = a.date_input("Discharge date range", value=(dmin, dmax), min_value=dmin, max_value=dmax, key=k("dates"))
        months = b.multiselect("Months", sorted(df["month"].unique()), key=k("months"), placeholder="All months")
        bands = c.multiselect("Risk level", BANDS, default=BANDS, format_func=lambda x: theme.BAND_TEXT[x], key=k("bands"))
        d, e, f, g = st.columns(4)
        age = d.multiselect("Age group", data.AGE_LABELS, key=k("age"), placeholder="All ages")
        sex = e.multiselect("Sex", sorted(df["sex"].dropna().unique()), key=k("sex"), placeholder="All")
        svc = f.multiselect("Clinical service", sorted(df["service_line"].dropna().unique()), key=k("svc"), placeholder="All")
        ins = g.multiselect("Insurance", sorted(df["insurance"].dropna().unique()), key=k("ins"), placeholder="All")
        h, i, j = st.columns([1, 1, 1])
        adm = h.multiselect("Admission type", sorted(df["admission_type"].dropna().unique()), key=k("adm"), placeholder="All")
        dis = i.multiselect("Discharged to", sorted(df["discharge_disposition"].dropna().unique()), key=k("dis"), placeholder="All")
        j.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if j.button("Reset filters"):
            st.session_state["dash_reset"] = n + 1
            st.rerun()
    m = df["risk_band"].isin(bands)
    if isinstance(dr, (tuple, list)) and len(dr) == 2:
        m &= (df.discharge_dt.dt.date >= dr[0]) & (df.discharge_dt.dt.date <= dr[1])
    if months:
        m &= df["month"].isin(months)
    for col, sel in (("age_group", age), ("sex", sex), ("service_line", svc), ("insurance", ins),
                     ("admission_type", adm), ("discharge_disposition", dis)):
        if sel:
            m &= df[col].isin(sel)
    return df[m]


def _bar_by(df, col, order=None, horizontal=False, title=""):
    g = df.groupby(col, observed=True).agg(risk=("risk_score", "mean"), n=("risk_score", "size"),
                                           high=("risk_band", lambda s: (s == "high").mean())).reset_index()
    g = g[g.n >= 5]
    if order:
        g[col] = pd.Categorical(g[col], [o for o in order if o in set(g[col])], ordered=True)
        g = g.sort_values(col)
    elif horizontal:
        g = g.sort_values("risk")
    hov = "<b>%{customdata[0]}</b><br>Average risk %{customdata[1]:.1%}<br>High risk %{customdata[2]:.0%}<br>%{customdata[3]:,} patients<extra></extra>"
    cd = g[[col, "risk", "high", "n"]].to_numpy()
    if horizontal:
        fig = go.Figure(go.Bar(x=g["risk"], y=g[col], orientation="h", marker_color=theme.GREEN, customdata=cd, hovertemplate=hov))
        fig.update_xaxes(tickformat=".0%", title="Average predicted risk")
    else:
        fig = go.Figure(go.Bar(x=g[col].astype(str), y=g["risk"], marker_color=theme.GREEN, customdata=cd, hovertemplate=hov))
        fig.update_yaxes(tickformat=".0%", title="Average predicted risk")
    fig.update_layout(bargap=0.3)
    return theme.style_fig(fig, height=330, title=title, legend=False)


def _monthly(df):
    g = df.groupby(["month", "risk_band"]).size().reset_index(name="n")
    fig = go.Figure()
    for b in BANDS:
        s = g[g.risk_band == b]
        fig.add_bar(name=theme.BAND_TEXT[b], x=s["month"], y=s["n"], marker_color=theme.BAND_COLORS[b],
                    marker_line=dict(color="#fff", width=1.5),
                    hovertemplate="%{x}<br>" + theme.BAND_TEXT[b] + ": %{y:,} patients<extra></extra>")
    fig.update_layout(barmode="stack", bargap=0.25)
    fig.update_yaxes(title="Discharges")
    return theme.style_fig(fig, height=330, title="Discharges per month by risk level")


def _trend(df):
    g = df.groupby("month").agg(avg=("risk_score", "mean"), high=("risk_band", lambda s: (s == "high").mean()),
                                n=("risk_score", "size")).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["month"], y=g["avg"], mode="lines+markers", name="Average risk",
                             line=dict(color=theme.DARK, width=2.5), marker=dict(size=8, line=dict(color="#fff", width=2)),
                             customdata=g["n"], hovertemplate="%{x}<br>Average risk %{y:.1%}<br>%{customdata:,} patients<extra></extra>"))
    fig.update_yaxes(tickformat=".0%", title="Average predicted risk", rangemode="tozero")
    return theme.style_fig(fig, height=330, title="Average risk over time", legend=False)


def _donut(df):
    c = df["risk_band"].value_counts().reindex(BANDS).fillna(0)
    fig = go.Figure(go.Pie(labels=[theme.BAND_TEXT[b] for b in BANDS], values=c.values, hole=0.62, sort=False,
                           marker=dict(colors=[theme.BAND_COLORS[b] for b in BANDS], line=dict(color="#fff", width=3)),
                           textinfo="percent", hovertemplate="%{label}: %{value:,} patients (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{int(c.sum()):,}</b><br>patients", showarrow=False, font=dict(size=16, color=theme.DARK))
    return theme.style_fig(fig, height=330, title="Share of patients by risk level")


def _hist(df):
    fig = go.Figure(go.Histogram(x=df["risk_score"], nbinsx=50, marker_color=theme.MID,
                                 hovertemplate="Risk %{x:.0%}: %{y:,} patients<extra></extra>"))
    for x, name in ((config.RISK_LOW_MAX, "medium risk starts"), (config.RISK_MEDIUM_MAX, "high risk starts")):
        fig.add_vline(x=x, line_dash="dash", line_color=theme.MUTED, annotation_text=name, annotation_font_size=11)
    fig.update_xaxes(tickformat=".0%", title="Predicted readmission risk")
    fig.update_yaxes(title="Patients")
    return theme.style_fig(fig, height=330, title="Distribution of predicted risk", legend=False)


def _heat(df):
    g = df[df.age_group != "Unknown"].pivot_table(index="service_line", columns="age_group", values="risk_score",
                                                   aggfunc="mean", observed=True)
    n = df[df.age_group != "Unknown"].pivot_table(index="service_line", columns="age_group", values="risk_score",
                                                   aggfunc="size", observed=True)
    g = g.reindex(columns=[a for a in data.AGE_LABELS if a in g.columns])
    n = n.reindex(index=g.index, columns=g.columns)
    g = g.where(n >= 10)                                  # hide cells that rest on very few patients
    fig = go.Figure(go.Heatmap(z=g.values, x=list(g.columns), y=list(g.index), colorscale=theme.GREENS,
                               customdata=n.values, colorbar=dict(title="Avg risk", tickformat=".0%"),
                               hovertemplate="%{y}, %{x}<br>Average risk %{z:.1%}<br>%{customdata:,} patients<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return theme.style_fig(fig, height=360, title="Average risk by clinical service and age group", legend=False)


def _main_reason(reasons):
    ups = [r for r in reasons if r.get("impact", 0) > 0] if isinstance(reasons, list) else []
    return labels.humanize(ups[0]["feature"]) if ups else ""


def _table(df):
    top = df.sort_values("risk_score", ascending=False).head(50)
    out = pd.DataFrame({
        "Encounter": top["encounter_id"], "Discharge date": top["discharge_dt"].dt.strftime("%d %b %Y"),
        "Age": top["age"].where(top["age"] <= 110), "Sex": top["sex"], "Clinical service": top["service_line"],
        "Length of stay (days)": top["los_days"].round(1), "Readmission risk": top["risk_score"],
        "Risk level": top["risk_band"].map(theme.BAND_TEXT),
        "Main factor raising risk": top["top_reasons"].map(_main_reason),
    })
    st.dataframe(out, hide_index=True, width="stretch", height=360,
                 column_config={"Readmission risk": st.column_config.ProgressColumn(
                     "Readmission risk", format="percent", min_value=0, max_value=1)})
    st.download_button("Download these 50 patients (CSV)", out.to_csv(index=False).encode(), "highest_risk_patients.csv",
                       "text/csv")


def render():
    user = auth.current_user()
    theme.page_header("Hospital dashboard", "Predicted 30-day readmission risk across all patients in the reserved data.")
    df = data.scores_frame()
    if df.empty:
        st.info("Patient scores are not ready yet.")
        if user["role"] == "admin":
            _refresh_scores_button()
        else:
            st.caption("Please ask an administrator to prepare them.")
        return
    live = data.live_label()
    if df["model_version"].iloc[0] != live and user["role"] == "admin":
        st.warning(f"These scores come from model {df['model_version'].iloc[0]}, but {live} is live.")
        _refresh_scores_button("Re-score all patients")

    f = _filters(df)
    st.caption(f"Scores from model {df['model_version'].iloc[0]} | {len(f):,} of {len(df):,} patients shown")
    if f.empty:
        st.warning("No patients match these filters.")
        return

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Patients", f"{len(f):,}")
    hi = (f.risk_band == "high").sum()
    k2.metric("High risk", f"{hi:,}", help=f"{hi / len(f):.1%} of the patients shown")
    k3.metric("Average risk", f"{f.risk_score.mean():.1%}")
    k4.metric("Flagged for follow-up", f"{(f.risk_score >= config.CLASSIFICATION_THRESHOLD).mean():.0%}",
              help=f"Patients with risk of {config.CLASSIFICATION_THRESHOLD:.0%} or more")
    k5.metric("Average stay", f"{f.los_days.mean():.1f} days")

    a, b = st.columns([1.6, 1])
    with a:
        theme.show(_monthly(f))
    with b:
        theme.show(_donut(f))
    a, b = st.columns(2)
    with a:
        theme.show(_trend(f))
    with b:
        theme.show(_hist(f))
    a, b = st.columns(2)
    with a:
        theme.show(_bar_by(f[f.age_group != "Unknown"], "age_group", data.AGE_LABELS, title="Average risk by age group"))
    with b:
        theme.show(_bar_by(f, "service_line", horizontal=True, title="Average risk by clinical service"))
    a, b = st.columns([1.3, 1])
    with a:
        theme.show(_heat(f))
    with b:
        theme.show(_bar_by(f[f.stay_group != "Unknown"], "stay_group",
                           ["0-2 days", "3-4 days", "5-7 days", "8-14 days", "Over 14 days"], title="Average risk by length of stay"))
    theme.show(_bar_by(f, "discharge_disposition", horizontal=True, title="Average risk by where the patient went"))

    st.subheader("Patients with the highest risk")
    _table(f)
