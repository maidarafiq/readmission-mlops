"""Discharge-planner dashboard. Owner: Person 4.

Phase 0 version calls the placeholder API. Build out the three pages
(Patient risk, Ward overview, Model health) per the implementation guide,
Person 4, Steps 1-3.
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Readmission Risk", layout="wide")
st.title("30-day readmission risk")

eid = st.number_input("Encounter ID", step=1, format="%d")
if st.button("Score patient"):
    try:
        out = requests.post(f"{API_URL}/predict", json={"encounter_id": int(eid)}, timeout=10).json()
        st.metric("Readmission risk", f"{out['readmission_probability']:.1%}")
        st.write(f"Risk band: **{out['risk_band']}** · model version {out['model_version']}")
    except requests.RequestException as e:
        st.error(f"Could not reach the API at {API_URL}: {e}")
