"""Entry point: login, then the pages that the user's role allows."""
import streamlit as st

from webapp import auth, data, theme
from webapp.views import alerts, dashboard, model_health, prediction, retraining, simulation


def run():
    st.set_page_config(page_title="Readmission Risk Console", page_icon="🏥", layout="wide")
    theme.inject_css()
    eng = data.engine()
    user = auth.current_user()
    if not user:
        auth.login_screen(eng)
        st.stop()

    clinical = [
        st.Page(prediction.render, title="Patient prediction", icon=":material/stethoscope:", url_path="prediction", default=True),
        st.Page(dashboard.render, title="Hospital dashboard", icon=":material/monitoring:", url_path="dashboard"),
    ]
    sections = {"Clinical": clinical}
    if user["role"] == "admin":
        sections["Administration"] = [
            st.Page(model_health.render, title="Model health", icon=":material/health_and_safety:", url_path="model-health"),
            st.Page(alerts.render, title="Alerts", icon=":material/notifications_active:", url_path="alerts"),
            st.Page(simulation.render, title="Simulation", icon=":material/play_circle:", url_path="simulation"),
            st.Page(retraining.render, title="Retraining", icon=":material/model_training:", url_path="retraining"),
        ]
    nav = st.navigation(sections)
    with st.sidebar:
        st.markdown(f"<div class='brand'><b>Readmission Risk Console</b><br>"
                    f"<span>Signed in as {user['username']} ({'administrator' if user['role'] == 'admin' else 'hospital staff'})</span></div>",
                    unsafe_allow_html=True)
        st.caption(f"Live model: {data.live_label()}")
        if st.button("Sign out", width="stretch"):
            auth.logout()
            st.rerun()
    nav.run()
