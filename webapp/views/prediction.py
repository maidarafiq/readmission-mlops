"""Patient prediction: pick a patient, details fill in, adjust if needed, predict, understand why."""
import random
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from webapp import auth, data, labels, scoring, theme

RAISE, LOWER = "#d4572a", theme.GREEN
ACTION = {
    "low": "Routine discharge instructions and the usual follow-up are likely enough.",
    "medium": "Consider a follow-up call and make sure the follow-up appointment is booked.",
    "high": "Prioritise for transition-of-care follow-up: early appointment, medication review and a call after discharge.",
}


# ----------------------------------------------------------------- patient picker
def _filtered(idx: pd.DataFrame) -> pd.DataFrame:
    with st.expander("Find a patient", expanded=True):
        a, b, c = st.columns([1.1, 1.5, 1.2])
        text = a.text_input("Encounter ID contains", placeholder="for example E8602").strip().upper()
        dmin, dmax = idx.discharge_dt.min().date(), idx.discharge_dt.max().date()
        dr = b.date_input("Discharge date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
        ages = idx["age"].where(idx["age"] <= 110).dropna()
        amin, amax = int(ages.min()), int(ages.max())
        age = c.slider("Age", amin, amax, (amin, amax))
        d, e, f = st.columns(3)
        sex = d.multiselect("Sex", sorted(idx["sex"].dropna().unique()))
        svc = e.multiselect("Clinical service", sorted(idx["service_line"].dropna().unique()))
        adm = f.multiselect("Admission type", sorted(idx["admission_type"].dropna().unique()))
    m = pd.Series(True, index=idx.index)
    if text:
        m &= idx.encounter_id.str.contains(text, regex=False)
    if isinstance(dr, (tuple, list)) and len(dr) == 2:
        m &= (idx.discharge_dt.dt.date >= dr[0]) & (idx.discharge_dt.dt.date <= dr[1])
    m &= idx["age"].between(age[0], age[1]) | (idx["age"] > 110)
    for col, sel in (("sex", sex), ("service_line", svc), ("admission_type", adm)):
        if sel:
            m &= idx[col].isin(sel)
    return idx[m]


def _pick_random(options):
    if options:
        st.session_state["pred_enc"] = random.choice(options)


# ----------------------------------------------------------------- form
def _isnull(v):
    return v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA


def _widget(spec, orig, eid, levels):
    f, key = spec["f"], f"fld_{eid}_{spec['f']}"
    label = labels.field_label(spec)
    if spec["kind"] in ("int", "float"):
        is_int = spec["kind"] == "int"
        lo, hi, step = spec["lo"], spec["hi"], spec["step"]
        if not _isnull(orig):                                   # never clip a real value
            lo, hi = min(lo, orig), max(hi, orig)
        cast = int if is_int else float
        val = None if _isnull(orig) else cast(orig)
        v = st.number_input(label, min_value=cast(lo), max_value=cast(hi), value=val, step=cast(step),
                            key=key, placeholder="Not recorded",
                            format="%d" if is_int else ("%.0f" if step >= 1 else "%.1f"))
        return None if v is None else float(v)
    if spec["kind"] == "yesno":
        opts = ["Yes", "No", "Not recorded"]
        cur = "Not recorded" if _isnull(orig) else ("Yes" if float(orig) > 0 else "No")
        v = st.selectbox(label, opts, index=opts.index(cur), key=key)
        return {"Yes": 1.0, "No": 0.0}.get(v)
    opts = list(levels) + ["Not recorded"]
    cur = str(orig) if not _isnull(orig) and str(orig) in opts else "Not recorded"
    v = st.selectbox(label, opts, index=opts.index(cur), key=key, format_func=lambda x: str(x).replace("_", " "))
    return None if v == "Not recorded" else v


def _changed(orig, new, kind):
    if _isnull(orig) and new is None:
        return False
    if _isnull(orig) or new is None:
        return True
    return str(orig) != str(new) if kind == "cat" else abs(float(orig) - float(new)) > 1e-9


# ----------------------------------------------------------------- result charts
def _meter(p):
    xmax = max(0.5, p * 1.15)
    fig = go.Figure()
    for lo, hi, band in ((0, config.RISK_LOW_MAX, "low"), (config.RISK_LOW_MAX, config.RISK_MEDIUM_MAX, "medium"),
                         (config.RISK_MEDIUM_MAX, xmax, "high")):
        fig.add_shape(type="rect", x0=lo, x1=hi, y0=0, y1=1, fillcolor=theme.BAND_COLORS[band], opacity=.85, line_width=0)
        fig.add_annotation(x=(lo + hi) / 2, y=0.5, text=theme.BAND_TEXT[band].replace(" risk", ""), showarrow=False,
                           font=dict(color="#fff", size=12))
    fig.add_trace(go.Scatter(x=[p], y=[1.35], mode="markers+text", text=[f"{p:.1%}"], textposition="top center",
                             marker=dict(symbol="triangle-down", size=16, color=theme.DARK), hoverinfo="skip",
                             showlegend=False))
    fig.update_xaxes(range=[0, xmax], tickformat=".0%", showgrid=False)
    fig.update_yaxes(visible=False, range=[0, 1.9])
    return theme.style_fig(fig, height=140, legend=False)


def _drivers(contrib, X, n=8):
    c = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:n][::-1]
    names = [f"{labels.humanize(f)}: {labels.fmt_value(f, X.iloc[0][f])}" for f in c.index]
    fig = go.Figure(go.Bar(
        x=c.values, y=names, orientation="h", marker_color=[RAISE if v > 0 else LOWER for v in c.values],
        hovertemplate="%{y}<br>%{customdata}<extra></extra>",
        customdata=["raises the risk" if v > 0 else "lowers the risk" for v in c.values]))
    fig.update_xaxes(title="lowers risk   <   effect on this patient   >   raises risk", zeroline=True,
                     zerolinecolor=theme.DARK, showticklabels=False)
    fig.update_layout(bargap=0.35)
    return theme.style_fig(fig, height=max(300, 42 * len(c) + 60), legend=False)


def _cohort_hist(scores, p):
    fig = go.Figure(go.Histogram(x=scores["risk_score"], nbinsx=45, marker_color=theme.LIGHT,
                                 hovertemplate="Risk %{x:.0%}: %{y} patients<extra></extra>"))
    fig.add_vline(x=p, line_color=theme.DARK, line_width=3, annotation_text="This patient",
                  annotation_font_color=theme.DARK)
    fig.update_xaxes(title="Predicted readmission risk", tickformat=".0%")
    fig.update_yaxes(title="Patients")
    return theme.style_fig(fig, height=300, title="Where this patient sits among all scored patients", legend=False)


PCT_FIELDS = [("age", "Age"), ("los_days", "Length of stay"), ("dx_n", "Diagnoses"), ("med_n_cont", "Medications at discharge"),
              ("pu_IP_365d", "Inpatient visits, past year"), ("pu_ED_365d", "Emergency visits, past year")]


def _percentiles(scores, X):
    names, pct, hover = [], [], []
    for f, lab in PCT_FIELDS:
        v = X.iloc[0].get(f)
        if f not in scores or _isnull(v):
            continue
        s = scores[f].dropna()
        pr = ((s < v).mean() + (s <= v).mean()) / 2 * 100
        names.append(lab)
        pct.append(pr)
        hover.append(f"{labels.fmt_value(f, v)} (typical patient: {labels.fmt_value(f, s.median())})")
    if not names:
        return None
    fig = go.Figure(go.Bar(x=pct, y=names, orientation="h", marker_color=theme.GREEN,
                           customdata=hover, hovertemplate="%{y}<br>%{customdata}<br>Higher than %{x:.0f}% of patients<extra></extra>"))
    fig.add_vline(x=50, line_dash="dot", line_color=theme.MUTED, annotation_text="typical", annotation_position="top")
    fig.update_xaxes(range=[0, 100], title="Percentile among scored patients")
    fig.update_yaxes(autorange="reversed")
    return theme.style_fig(fig, height=300, title="How this patient compares", legend=False)


def _prior_visits(X):
    kinds = [("IP", "Inpatient"), ("ED", "Emergency"), ("OP", "Outpatient")]
    wins = [(30, "30 days"), (90, "90 days"), (180, "6 months"), (365, "1 year")]
    fig = go.Figure()
    shades = [theme.DARK, theme.MID, theme.LIGHT]
    ok = False
    for (k, name), col in zip(kinds, shades):
        ys = [X.iloc[0].get(f"pu_{k}_{w}d") for w, _ in wins]
        if any(not _isnull(y) for y in ys):
            ok = True
            fig.add_bar(name=name, x=[w for _, w in wins], y=[0 if _isnull(y) else y for y in ys], marker_color=col)
    if not ok:
        return None
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_yaxes(title="Visits", dtick=1)
    return theme.style_fig(fig, height=300, title="Hospital visits before this admission")


def _unit_time(X):
    units = [("ut_h_ED", "Emergency department"), ("ut_h_WARD", "General ward"), ("ut_h_ICU", "Intensive care"),
             ("ut_h_STEPDOWN", "Step-down unit")]
    vals = [(n, X.iloc[0].get(f)) for f, n in units if f in X.columns and not _isnull(X.iloc[0].get(f))]
    if not vals or sum(v for _, v in vals) == 0:
        return None
    fig = go.Figure(go.Bar(x=[v for _, v in vals], y=[n for n, _ in vals], orientation="h", marker_color=theme.GREEN,
                           hovertemplate="%{y}: %{x:.1f} hours<extra></extra>"))
    fig.update_xaxes(title="Hours")
    fig.update_yaxes(autorange="reversed")
    return theme.style_fig(fig, height=260, title="Time spent in each unit", legend=False)


def _ranges(X):
    rows = []
    for f, (lo, hi) in labels.REFERENCE.items():
        v = X.iloc[0].get(f)
        if f in X.columns and not _isnull(v):
            spec = next(s for s in labels.EDIT_FIELDS if s["f"] == f)
            rows.append((labels.field_label(spec), float(v), lo, hi, spec.get("unit", "")))
    if not rows:
        return None
    fig = go.Figure()
    fig.add_vrect(x0=0, x1=1, fillcolor=theme.PALE, line_width=0, annotation_text="typical range",
                  annotation_position="top left", annotation_font_color=theme.GREEN)
    xs, ys, cols, hov = [], [], [], []
    for name, v, lo, hi, unit in rows:
        pos = (v - lo) / (hi - lo)
        xs.append(max(-1.0, min(2.0, pos)))
        ys.append(name)
        cols.append(theme.GREEN if 0 <= pos <= 1 else "#c0392b")
        hov.append(f"{v:g} {unit} (typical {lo:g} to {hi:g})")
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(size=16, color=cols, line=dict(color="#fff", width=2)),
                             customdata=hov, hovertemplate="%{y}<br>%{customdata}<extra></extra>", showlegend=False))
    fig.update_xaxes(range=[-1.1, 2.1], showticklabels=False, title="below typical   <-   typical range   ->   above typical")
    fig.update_yaxes(autorange="reversed")
    return theme.style_fig(fig, height=max(280, 46 * len(rows) + 90), legend=False,
                           title="Last labs and vitals compared with typical adult ranges")


# ----------------------------------------------------------------- result block
def _result(r, scores):
    res = r["res"]
    p, band = res["probability"], res["band"]
    a, b, c = st.columns([1.1, 1.1, 2.2])
    with a:
        st.markdown(f"<div class='card'><div class='small'>30-day readmission risk</div>"
                    f"<div class='risk-number'>{p:.1%}</div>{theme.band_chip(band)}</div>", unsafe_allow_html=True)
    with b:
        st.metric("Follow-up flag", "Flagged" if p >= config.CLASSIFICATION_THRESHOLD else "Not flagged",
                  help=f"Patients at or above {config.CLASSIFICATION_THRESHOLD:.0%} risk are flagged for follow-up.")
        if len(scores):
            st.metric("Average patient", f"{scores['risk_score'].mean():.1%}")
    with c:
        if r["edited"]:
            diff = (p - r["base_p"]) * 100
            theme.banner(f"You changed {len(r['edited'])} detail(s). Risk from the original record: "
                         f"<b>{r['base_p']:.1%}</b>. With your changes: <b>{p:.1%}</b> ({diff:+.1f} points).",
                         theme.GREEN)
        st.markdown(f"**Suggested follow-up:** {ACTION[band]}")
        st.caption(f"Model {r['label']}. These are general suggestions; follow your hospital's own discharge policy.")
    theme.show(_meter(p))

    X = res["row"]
    tabs = st.tabs(["Why this score", "Compared with other patients", "Patient history", "Labs and vitals"])
    with tabs[0]:
        left, right = st.columns([1.5, 1])
        contrib = res["contrib"]
        with left:
            theme.show(_drivers(contrib, X))
        with right:
            up = [x for x in res["reasons"] if x["impact"] > 0][:4]
            down = [x for x in res["reasons"] if x["impact"] < 0][:4]
            st.markdown("**Raising the risk**")
            for x in up or [None]:
                st.markdown("- " + (labels.sentence(x).replace(" raises the risk", "") if x else "nothing notable"))
            st.markdown("**Lowering the risk**")
            for x in down or [None]:
                st.markdown("- " + (labels.sentence(x).replace(" lowers the risk", "") if x else "nothing notable"))
            st.caption("Reasons come from the gradient-boosting part of the model. They describe the model, "
                       "not a clinical cause.")
    with tabs[1]:
        if len(scores):
            l, rr = st.columns(2)
            with l:
                theme.show(_cohort_hist(scores, p))
            with rr:
                fig = _percentiles(scores, X)
                if fig:
                    theme.show(fig)
        else:
            st.info("Comparison charts appear once the patients have been scored (ask an administrator).")
    with tabs[2]:
        l, rr = st.columns(2)
        f1, f2 = _prior_visits(X), _unit_time(X)
        with l:
            theme.show(f1) if f1 else st.info("No earlier visits on record.")
        with rr:
            theme.show(f2) if f2 else st.info("No unit-time data for this stay.")
    with tabs[3]:
        fig = _ranges(X)
        theme.show(fig) if fig else st.info("No lab or vital results recorded for this patient.")
        st.caption("Ranges are typical adult values for orientation only. They are not diagnostic limits.")


# ----------------------------------------------------------------- page
def render():
    user = auth.current_user()
    theme.page_header("Patient readmission prediction",
                      "Pick a patient, review or adjust the details, then predict the 30-day readmission risk.")
    try:
        model, meta = data.live_model()
        idx = data.patient_index()
    except Exception as e:
        st.error("The prediction service is not ready yet. Ask an administrator to check the model and database.")
        st.caption(f"Detail: {type(e).__name__}")
        return
    label = data.live_label()

    matches = _filtered(idx)
    st.caption(f"{len(matches):,} of {len(idx):,} patients match the filters.")
    if matches.empty:
        st.warning("No patients match these filters.")
        return
    shown = matches.head(2000)
    info = shown.set_index("encounter_id")
    options = list(info.index)
    if st.session_state.get("pred_enc") not in options:
        st.session_state.pop("pred_enc", None)
    a, b = st.columns([4, 1])
    def _name(e):
        r = info.loc[e]
        age = "age unknown" if _isnull(r["age"]) or r["age"] > 110 else f"{int(r['age'])} y"
        return f"{e}  |  discharged {r['discharge_dt']:%d %b %Y}  |  {age}  |  {r['service_line']}"

    eid = a.selectbox("Patient (encounter)", options, key="pred_enc", format_func=_name)
    b.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    b.button("Random patient", on_click=_pick_random, args=(options,), width="stretch")
    if len(matches) > len(shown):
        st.caption("Showing the first 2,000 matches. Narrow the filters to see others.")

    row = data.patient_row(eid)
    if row.empty:
        st.error("This patient's record could not be found.")
        return
    orig = row.iloc[0]
    levels = data.schema()["categorical_levels"]

    st.subheader("Patient details")
    st.caption("Filled in from the record. Change any value to see how it would affect the risk, "
               "then press Predict. The other model inputs are taken from the patient's record.")
    with st.form(f"form_{eid}"):
        inputs = {}
        for g in labels.GROUPS:
            specs = [s for s in labels.EDIT_FIELDS if s["group"] == g and s["f"] in row.columns]
            if not specs:
                continue
            st.markdown(f"**{g}**")
            cols = st.columns(4)
            for i, spec in enumerate(specs):
                with cols[i % 4]:
                    inputs[spec["f"]] = _widget(spec, orig[spec["f"]], eid, levels.get(spec["f"], []))
        go_ = st.form_submit_button("Predict readmission risk", type="primary")

    if go_:
        kinds = {s["f"]: s["kind"] for s in labels.EDIT_FIELDS}
        edited = {f: v for f, v in inputs.items() if _changed(orig[f], v, kinds[f])}
        try:
            base = scoring.predict_one(model, row)
            res = scoring.predict_one(model, row, edited) if edited else base
        except Exception as e:
            st.error("The prediction could not be calculated. Please check the values and try again.")
            st.caption(f"Detail: {type(e).__name__}: {e}")
            return
        shown_edits = {labels.humanize(f): {"from": labels.fmt_value(f, orig[f]), "to": labels.fmt_value(f, v)}
                       for f, v in edited.items()}
        scoring.save_staff_prediction(data.engine(), user["username"], eid, label, res, base["probability"],
                                      shown_edits, res["reasons"])
        st.session_state["pred_result"] = dict(eid=eid, res=res, base_p=base["probability"], edited=shown_edits,
                                               label=label, at=datetime.now())

    r = st.session_state.get("pred_result")
    if r and r["eid"] == eid:
        st.divider()
        st.subheader(f"Result for {eid}")
        _result(r, data.scores_frame())
    else:
        st.info("Press **Predict readmission risk** to see the result.")
