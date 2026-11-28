"""Tests for src/monitoring/thresholds.py and thresholds.yaml."""
import copy

import pytest

from src.monitoring.thresholds import (
    ALERT, OK, WARN, ThresholdError, classify, load_thresholds, validate,
)


@pytest.fixture
def thresholds():
    return load_thresholds()


def test_yaml_file_loads_and_is_valid(thresholds):
    assert thresholds["version"] == 1
    assert thresholds["schedule"]["label_delay_days"] == 30


def test_classify_boundaries():
    assert classify(0.05, warn=0.10, alert=0.20) == OK
    assert classify(0.10, warn=0.10, alert=0.20) == WARN    # reaching the line counts
    assert classify(0.19, warn=0.10, alert=0.20) == WARN
    assert classify(0.20, warn=0.10, alert=0.20) == ALERT
    assert classify(None, warn=0.10, alert=0.20) == OK      # no data yet, nothing to flag


def test_auc_drop_example(thresholds):
    q = thresholds["model_quality"]
    champion_auc, current_auc = 0.75, 0.725                  # a drop of 0.025
    assert classify(champion_auc - current_auc, q["auc_drop_warn"], q["auc_drop_alert"]) == ALERT


def test_rejects_warn_not_below_alert(thresholds):
    bad = copy.deepcopy(thresholds)
    bad["input_drift"]["psi_warn"] = 0.3                     # above psi_alert of 0.2
    with pytest.raises(ThresholdError, match="input_drift"):
        validate(bad)


def test_rejects_missing_section(thresholds):
    bad = copy.deepcopy(thresholds)
    del bad["calibration"]
    with pytest.raises(ThresholdError, match="calibration"):
        validate(bad)


def test_rejects_unknown_retraining_trigger(thresholds):
    bad = copy.deepcopy(thresholds)
    bad["retraining"]["trigger_on"] = ["model_quality", "weather"]
    with pytest.raises(ThresholdError, match="weather"):
        validate(bad)


def test_rejects_empty_feature_list(thresholds):
    bad = copy.deepcopy(thresholds)
    bad["input_drift"]["key_features"] = []
    with pytest.raises(ThresholdError):
        validate(bad)
