"""Tests for src/monitoring/logger.py. Each test uses its own temporary database."""
import numpy as np
import pandas as pd
import pytest

from src.monitoring import logger


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "predictions.db"
    monkeypatch.setenv("MONITORING_DB", str(path))
    return path


def test_logs_one_row_per_prediction(db):
    assert logger.log_prediction("E1", 0.27, "1", latency_ms=40.0, risk_band="high")
    assert logger.log_prediction("E2", 0.05, "1", latency_ms=35.0, risk_band="low")
    df = logger.read_predictions()
    assert len(df) == 2
    assert df.encounter_id.tolist() == ["E1", "E2"]
    assert df.label.isna().all()                       # no outcomes known yet


def test_features_round_trip_including_numpy_and_nan(db):
    feats = {"age": np.int64(71), "los_days": np.float64(4.2), "dp_followup_days": np.nan}
    logger.log_prediction("E1", 0.3, "1", features=feats)
    row = logger.read_predictions().iloc[0]
    assert row["age"] == 71
    assert row["los_days"] == pytest.approx(4.2)
    assert pd.isna(row["dp_followup_days"])


def test_labels_arrive_later(db):
    for eid in ["E1", "E2", "E3"]:
        logger.log_prediction(eid, 0.2, "1")
    updated = logger.add_labels({"E1": 1, "E3": 0})
    assert updated == 2
    labelled = logger.read_predictions(labelled_only=True)
    assert dict(zip(labelled.encounter_id, labelled.label)) == {"E1": 1, "E3": 0}


def test_labels_from_a_pandas_series(db):
    logger.log_prediction("E1", 0.2, "1")
    assert logger.add_labels(pd.Series({"E1": 1})) == 1


def test_invalid_label_rejected(db):
    logger.log_prediction("E1", 0.2, "1")
    with pytest.raises(ValueError):
        logger.add_labels({"E1": 2})


def test_simulated_time_and_date_filter(db):
    logger.log_prediction("E1", 0.2, "1", ts="2022-09-05", discharge_dt="2022-09-04")
    logger.log_prediction("E2", 0.2, "1", ts="2022-10-05", discharge_dt="2022-10-03")
    sept = logger.read_predictions(start="2022-09-01", end="2022-10-01")
    assert sept.encounter_id.tolist() == ["E1"]
    assert sept.discharge_dt.iloc[0].month == 9


def test_errors_logged_separately(db):
    logger.log_prediction("E1", 0.2, "1")
    logger.log_error("E404", "1", "encounter_id not found", latency_ms=3.0)
    assert len(logger.read_predictions()) == 1
    everything = logger.read_predictions(include_errors=True)
    assert everything.status.tolist() == ["ok", "error"]


def test_logging_failure_does_not_raise(tmp_path):
    bad_path = tmp_path / "a_folder"
    bad_path.mkdir()                                   # a folder, not a file: sqlite cannot open it
    assert logger.log_prediction("E1", 0.2, "1", path=bad_path) is False
