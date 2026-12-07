"""The promotion gate must not be fooled by noise, and must notice a real improvement."""
import numpy as np

from src.retrain import paired_bootstrap_gain


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    signal = y * 1.0 + rng.normal(0, 1.2, n)
    return y, signal, rng


def test_identical_models_have_no_significant_gain():
    y, s, _ = _data()
    lo, hi = paired_bootstrap_gain(y, s, s, n=200)
    assert lo <= 0 <= hi


def test_a_clearly_better_model_has_an_interval_above_zero():
    y, s, rng = _data()
    better = y * 1.8 + rng.normal(0, 1.2, len(y))
    lo, hi = paired_bootstrap_gain(y, s, better, n=200)
    assert lo > 0
