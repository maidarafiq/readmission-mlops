"""Parity test: the repository's model must match the Colab notebook's model v1.

Needs two local files, so it is skipped when they are missing:
  data/reference/validation_predictions.parquet   (saved by the notebook in artifacts/model_v1/)
  models/champion.joblib                           (created by `python -m src.train`)

Small differences are expected (different library versions and platforms), so the
checks use tolerances, not exact equality.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.config import CHAMPION_PATH, ROOT, TARGET

REFERENCE = ROOT / "data" / "reference" / "validation_predictions.parquet"

pytestmark = pytest.mark.skipif(
    not (REFERENCE.exists() and CHAMPION_PATH.exists()),
    reason="needs data/reference/validation_predictions.parquet and models/champion.joblib",
)


@pytest.fixture(scope="module")
def compared():
    from src.train import load_champion, load_partition

    ref = pd.read_parquet(REFERENCE)
    X, y = load_partition("validation")
    parts = load_champion().component_probabilities(X)
    ours = pd.DataFrame({
        "lr_probability": parts["Logistic Regression"],
        "lgb_probability": parts["LightGBM"],
        "xgb_probability": parts["XGBoost"],
    }, index=X.index)
    ours["ensemble_probability"] = ours.mean(axis=1)
    return ref, ours, y


def test_same_patients_in_the_same_order(compared):
    ref, ours, y = compared
    assert ref.index.equals(ours.index)
    assert (ref[TARGET].values == y.values).all()


# (minimum correlation, maximum mean absolute difference) per model.
# XGBoost samples rows and columns at random for every tree, and how it does so differs
# between XGBoost versions, so Colab and a laptop agree less closely there than for the
# other models. The ensemble, which is what the API serves, keeps the strict limits.
TOLERANCE = {
    "lr_probability": (0.999, 0.002),
    "lgb_probability": (0.999, 0.002),
    "xgb_probability": (0.99, 0.01),
    "ensemble_probability": (0.999, 0.002),
}


@pytest.mark.parametrize("col", list(TOLERANCE))
def test_each_model_matches_the_notebook(compared, col):
    ref, ours, _ = compared
    min_corr, max_diff = TOLERANCE[col]
    corr = np.corrcoef(ref[col], ours[col])[0, 1]
    diff = (ref[col] - ours[col]).abs().mean()
    assert corr > min_corr, f"{col}: correlation {corr:.5f}, needs above {min_corr}"
    assert diff < max_diff, f"{col}: mean difference {diff:.5f}, needs below {max_diff}"


def test_ensemble_auc_matches_the_notebook(compared):
    ref, ours, y = compared
    assert roc_auc_score(y, ours["ensemble_probability"]) == pytest.approx(
        roc_auc_score(y, ref["ensemble_probability"]), abs=0.002
    )
