"""Tests for the ReadmissionEnsemble wrapper (synthetic data, no real CSVs needed)."""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.config import CAT_COLS
from src.model import COMPONENTS, ReadmissionEnsemble
from tests.conftest import make_dataset


@pytest.fixture(scope="module")
def fitted(dataset):
    X, y = dataset
    return ReadmissionEnsemble().fit(X.iloc[:1100], y.iloc[:1100]), X.iloc[1100:], y.iloc[1100:]


def test_predict_proba_has_sklearn_shape_and_valid_probabilities(fitted):
    model, X, _ = fitted
    p = model.predict_proba(X)
    assert p.shape == (len(X), 2)
    assert np.allclose(p.sum(axis=1), 1)
    assert ((p >= 0) & (p <= 1)).all()


def test_ensemble_is_the_equal_weight_mean_of_its_three_members(fitted):
    model, X, _ = fitted
    parts = model.component_probabilities(X)
    assert set(parts) == set(COMPONENTS)
    assert np.allclose(model.predict_proba(X)[:, 1], np.mean(list(parts.values()), axis=0))


def test_model_learns_the_signal(fitted):
    model, X, y = fitted
    assert roc_auc_score(y, model.predict_proba(X)[:, 1]) > 0.65


def test_predict_applies_the_threshold(fitted):
    model, X, _ = fitted
    p = model.predict_proba(X)[:, 1]
    assert (model.predict(X) == (p >= model.threshold)).all()
    assert (model.predict(X, threshold=0.0) == 1).all()


def test_column_order_does_not_matter(fitted):
    model, X, _ = fitted
    shuffled = X[X.columns[::-1]]
    assert np.allclose(model.predict_proba(X), model.predict_proba(shuffled))


def test_plain_string_categories_and_unseen_levels_are_accepted(fitted):
    """The API sends strings, not pandas categoricals; a new hospital must not crash the model."""
    model, X, _ = fitted
    row = X.head(3).copy()
    for c in CAT_COLS:
        row[c] = row[c].astype(object)
    row.loc[row.index[0], "hospital_id"] = "H_NEW"
    p = model.predict_proba(row)
    assert np.isfinite(p).all()
    assert np.allclose(p[1:], model.predict_proba(X.head(3))[1:])


def test_missing_feature_column_is_a_clear_error(fitted):
    model, X, _ = fitted
    with pytest.raises(ValueError, match="missing"):
        model.predict_proba(X.drop(columns=["num_3"]))


def test_same_seed_gives_identical_model(dataset):
    X, y = dataset
    a = ReadmissionEnsemble().fit(X.iloc[:800], y.iloc[:800]).predict_proba(X.iloc[800:900])
    b = ReadmissionEnsemble().fit(X.iloc[:800], y.iloc[:800]).predict_proba(X.iloc[800:900])
    assert np.allclose(a, b)


def test_joblib_round_trip(fitted, tmp_path):
    model, X, _ = fitted
    joblib.dump(model, tmp_path / "m.joblib")
    again = joblib.load(tmp_path / "m.joblib")
    assert np.allclose(model.predict_proba(X), again.predict_proba(X))


def test_contributions_sum_to_the_lightgbm_log_odds(fitted):
    model, X, _ = fitted
    c = model.contributions(X.head(20))
    assert list(c.columns[:-1]) == model.feature_columns_ and c.columns[-1] == "bias"
    logit = np.log(model.component_probabilities(X.head(20))["LightGBM"]
                   / (1 - model.component_probabilities(X.head(20))["LightGBM"]))
    assert np.allclose(c.sum(axis=1), logit, atol=1e-6)
