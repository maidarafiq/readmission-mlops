"""Tests for src/monitoring/drift.py, using made-up data with known shifts."""
import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift import INSUFFICIENT, feature_drift, prediction_drift, psi
from src.monitoring.thresholds import ALERT, OK, load_thresholds

rng = np.random.default_rng(42)


def test_identical_samples_give_zero():
    x = rng.normal(size=5_000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-12)


def test_same_distribution_is_stable():
    assert psi(rng.normal(size=20_000), rng.normal(size=20_000)) < 0.02


def test_big_shift_is_large():
    assert psi(rng.normal(0, 1, 20_000), rng.normal(1, 1, 20_000)) > 0.2


def test_larger_shift_gives_larger_psi():
    ref = rng.normal(0, 1, 20_000)
    small = psi(ref, rng.normal(0.2, 1, 20_000))
    large = psi(ref, rng.normal(0.6, 1, 20_000))
    assert 0 < small < large


def test_discrete_feature_with_few_values():
    # like pu_IP_365d: counts 0-5, mostly zero
    ref = rng.choice(6, 20_000, p=[0.7, 0.15, 0.08, 0.04, 0.02, 0.01])
    same = rng.choice(6, 20_000, p=[0.7, 0.15, 0.08, 0.04, 0.02, 0.01])
    shifted = rng.choice(6, 20_000, p=[0.4, 0.25, 0.15, 0.1, 0.06, 0.04])
    assert psi(ref, same) < 0.02
    assert psi(ref, shifted) > 0.2


def test_change_in_missing_share_counts_as_drift():
    # like dp_followup_days: about half missing
    ref = np.where(rng.random(20_000) < 0.48, np.nan, rng.integers(1, 45, 20_000))
    cur = np.where(rng.random(20_000) < 0.80, np.nan, rng.integers(1, 45, 20_000))
    assert psi(ref, cur) > 0.2


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        psi([], [1.0, 2.0])


def _frames(shift_age: float, n: int = 3_000):
    def make(age_shift):
        return pd.DataFrame({
            "age": rng.normal(65 + age_shift, 15, n),
            "los_days": rng.gamma(2, 2.5, n),
        })
    return make(0), make(shift_age)


def test_feature_drift_flags_only_the_shifted_feature():
    ref, cur = _frames(shift_age=15)
    report, summary = feature_drift(ref, cur, features=["age", "los_days"])
    status = dict(zip(report.feature, report.status))
    assert status["age"] == ALERT
    assert status["los_days"] == OK
    assert summary["status"] == ALERT
    assert summary["alert_features"] == ["age"]


def test_feature_drift_stable_data_is_ok():
    ref, cur = _frames(shift_age=0)
    _, summary = feature_drift(ref, cur, features=["age", "los_days"])
    assert summary["status"] == OK


def test_too_few_rows_is_not_judged():
    ref, cur = _frames(shift_age=15)
    t = load_thresholds()
    _, summary = feature_drift(ref, cur.head(t["input_drift"]["min_rows"] - 1), features=["age"])
    assert summary["status"] == INSUFFICIENT


def test_missing_feature_raises():
    ref, cur = _frames(shift_age=0)
    with pytest.raises(KeyError, match="weight"):
        feature_drift(ref, cur, features=["weight"])


def test_prediction_drift():
    ref = rng.beta(1.2, 10, 10_000)                  # mean about 0.11, like a 10% readmission rate
    assert prediction_drift(ref, rng.beta(1.2, 10, 10_000))["status"] == OK
    assert prediction_drift(ref, rng.beta(2.5, 10, 10_000))["status"] == ALERT
