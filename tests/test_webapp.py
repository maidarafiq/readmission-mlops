"""Tests for the pieces of the Readmission Risk Console that need no database."""
import pandas as pd

from webapp import auth, labels
from webapp.views import _admin


def test_password_hash_roundtrip():
    h = auth.hash_password("correct horse battery")
    assert "correct horse" not in h
    assert auth.verify_password("correct horse battery", h)
    assert not auth.verify_password("wrong", h)
    assert not auth.verify_password("x", "not-a-hash")


def test_readable_names():
    assert labels.humanize("los_days") == "Length of stay (days)"
    assert labels.humanize("pu_ED_180d") == "Emergency visits in the past 6 months"
    assert labels.humanize("lab_Sodium_last") == "Sodium (at discharge)"
    assert labels.humanize("vit_SBP_d24_min").startswith("Systolic blood pressure")
    assert labels.humanize("some_new_field") == "Some new field"


def test_value_formats():
    assert labels.fmt_value("ut_icu_any", 1) == "Yes"
    assert labels.fmt_value("dc_dow", 5) == "Saturday"
    assert labels.fmt_value("age", float("nan")) == "not recorded"
    assert labels.fmt_value("los_days", 2.456) == "2.46"


def test_edit_fields_are_24_and_readable():
    assert len(labels.EDIT_FIELDS) == 24
    for spec in labels.EDIT_FIELDS:
        assert "_" not in labels.field_label(spec)
        assert labels.field_label(spec)[0].isupper()


def test_alert_events_follow_status_changes():
    t = pd.date_range("2022-01-01", periods=4, freq="7D")
    df = pd.DataFrame({"sim_time": t, "model_version": "v1", "metric_name": "psi_max",
                       "metric_value": [.05, .15, .3, .05], "status": ["ok", "warn", "alert", "ok"],
                       "warn_threshold": .1, "alert_threshold": .2})
    ev = _admin.alert_events(df).sort_values("time")
    assert list(ev["event"]) == ["Warning raised", "Escalated to alert", "Back to normal"]
