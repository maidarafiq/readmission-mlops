"""Tests for src/features.py.

Fast tests use tiny made-up data. The integration test reads the real
features.parquet and is skipped automatically when it has not been built
(for example in CI, where the raw CSVs are not available).
"""
import pandas as pd
import pytest

import json

from src.config import (
    CAT_COLS, DROP_COLS, FEATURE_SCHEMA_PATH, SPLIT_COUNTS, SPLIT_PATH, features_path, labels_path,
)
from src.features import norm_icd


def test_norm_icd_matches_differently_written_codes():
    codes = pd.Series(["e11.9", "E119", " I50.22 ", "n18-30"])
    assert norm_icd(codes).tolist() == ["E119", "E119", "I5022", "N1830"]


def test_excluded_columns_are_not_categories_used_by_model():
    assert not set(DROP_COLS) & set(CAT_COLS)


needs_features = pytest.mark.skipif(
    not features_path("train").exists(), reason="run `python -m src.make_split && python -m src.features` first"
)


@pytest.fixture(scope="module")
def schema():
    return json.loads(FEATURE_SCHEMA_PATH.read_text())


@pytest.fixture(scope="module")
def train():
    return pd.read_parquet(features_path("train"))


@needs_features
def test_partition_sizes_and_columns_match_schema(schema):
    for name, n in SPLIT_COUNTS.items():
        X = pd.read_parquet(features_path(name))
        y = pd.read_parquet(labels_path(name))
        assert len(X) == n and X.index.equals(y.index), name
        assert X.columns.tolist() == schema["feature_columns"], name
    assert schema["n_features"] == 378


@needs_features
def test_partitions_do_not_overlap():
    seen = set()
    for name in SPLIT_COUNTS:
        ids = set(pd.read_parquet(features_path(name)).index)
        assert not ids & seen, name
        seen |= ids


@needs_features
def test_categorical_levels_come_from_training_only(schema, train):
    for c in CAT_COLS:
        assert str(train[c].dtype) == "category", c
        assert train[c].cat.categories.tolist() == schema["categorical_levels"][c], c
        # every training level is actually used by some training row
        assert train[c].nunique() == len(schema["categorical_levels"][c]), c


@needs_features
def test_basic_plausibility(train):
    # About 180 encounters have birth_year 1900, a placeholder for "unknown", which gives
    # ages 119-123; real ages are 18-98. Kept as in the notebook (see src/features.py).
    assert train["age"].between(18, 123).all()
    assert (train["los_days"] >= 0).all()
    assert set(train["dc_weekend"].unique()) <= {0, 1}
    assert not [c for c in train.columns if "readmit" in c], "target leaked into features"
    assert not set(DROP_COLS) & set(train.columns)


@needs_features
def test_prior_visits_all_precede_admission(train):
    # pu_*_days_since is days between the prior visit and admission; it must be positive
    assert (train.filter(like="_days_since").min() > 0).all()


@needs_features
def test_labels_arrive_30_days_after_discharge():
    lab = pd.read_parquet(labels_path("validation"))
    assert ((lab["label_available_dt"] - lab["discharge_dt"]) == pd.Timedelta(days=30)).all()
    assert lab["readmit_30d"].isin([0, 1]).all()
