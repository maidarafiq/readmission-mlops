"""Database and model access for the app, with caching so pages stay fast."""
import json

import joblib
import pandas as pd
import sqlalchemy as sa
import streamlit as st

from src import config, db

COHORTS = ("future_dev", "future_demo")
# columns of the feature table that the dashboard needs next to each patient's score
DASH_COLS = ["age", "sex", "insurance", "service_line", "admission_type", "discharge_disposition",
             "los_days", "dx_n", "med_n_cont", "pu_IP_365d", "pu_ED_365d"]
AGE_BINS = [-1, 39, 54, 64, 74, 84, 110]
AGE_LABELS = ["Under 40", "40-54", "55-64", "65-74", "75-84", "85 and over"]


@st.cache_resource
def engine():
    return db.get_engine()


def q(sql: str, **params) -> pd.DataFrame:
    with engine().connect() as con:
        return pd.read_sql_query(sa.text(sql), con, params=params)


# ----------------------------------------------------------------- the live model
def champion_stamp() -> int:
    try:
        return config.CHAMPION_META_PATH.stat().st_mtime_ns
    except OSError:
        return 0


@st.cache_resource(max_entries=2, show_spinner="Loading the live model...")
def _load_model(stamp: int):
    meta = json.loads(config.CHAMPION_META_PATH.read_text())
    return joblib.load(config.CHAMPION_PATH), meta


def live_model():
    """(model, metadata). Reloaded automatically when a new model is promoted."""
    return _load_model(champion_stamp())


def live_label() -> str:
    try:
        return config.model_label(json.loads(config.CHAMPION_META_PATH.read_text())["version"])
    except Exception:
        return "unknown"


@st.cache_resource
def schema():
    return db.load_schema()


# ----------------------------------------------------------------- patients and scores
@st.cache_data(ttl=600, show_spinner=False)
def patient_index() -> pd.DataFrame:
    """One row per patient the staff can pick: the reserved future_dev and future_demo patients."""
    df = q("""SELECT s.encounter_id, s.split AS cohort, s.discharge_dt,
                     f."age", f."sex", f."service_line", f."admission_type", f."los_days"
              FROM features.encounter_split s JOIN features.encounter_features f USING (encounter_id)
              WHERE s.split IN ('future_dev', 'future_demo')
              ORDER BY s.discharge_dt, s.encounter_id""")
    df["discharge_dt"] = pd.to_datetime(df["discharge_dt"])
    return df


def patient_row(encounter_id: str) -> pd.DataFrame:
    """The patient's full record (all model inputs) with the training types restored."""
    return db.read_features(ids=[encounter_id], schema=schema(), engine=engine())


def scores_stamp():
    r = q("SELECT count(*) AS n, max(scored_at) AS t, max(model_version) AS v FROM mlops.patient_scores")
    return int(r.n[0]), str(r.t[0]), str(r.v[0])


@st.cache_data(ttl=600, show_spinner=False)
def _scores_frame(stamp) -> pd.DataFrame:
    cols = ", ".join(f'f."{c}"' for c in DASH_COLS)
    df = q(f"""SELECT p.encounter_id, p.cohort, p.risk_score, p.risk_band, p.model_version, p.top_reasons,
                      s.discharge_dt, {cols}
               FROM mlops.patient_scores p
               JOIN features.encounter_split s USING (encounter_id)
               JOIN features.encounter_features f USING (encounter_id)""")
    df["discharge_dt"] = pd.to_datetime(df["discharge_dt"])
    df["month"] = df["discharge_dt"].dt.to_period("M").astype(str)
    age = df["age"].where(df["age"] <= 110)            # ages above 110 are the 1900 placeholder
    df["age_group"] = pd.cut(age, AGE_BINS, labels=AGE_LABELS).astype(object).fillna("Unknown")
    df["stay_group"] = pd.cut(df["los_days"], [-0.01, 2, 4, 7, 14, 10_000],
                              labels=["0-2 days", "3-4 days", "5-7 days", "8-14 days", "Over 14 days"]
                              ).astype(object).fillna("Unknown")
    return df


def scores_frame() -> pd.DataFrame:
    """Every scored patient with readable attributes (empty if scoring has not run yet)."""
    stamp = scores_stamp()
    if stamp[0] == 0:
        return pd.DataFrame()
    return _scores_frame(stamp)


def clear_caches():
    patient_index.clear()
    _scores_frame.clear()
