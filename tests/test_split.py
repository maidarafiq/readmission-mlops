"""Tests for the chronological split. Uses synthetic data, so no CSVs are needed."""
import numpy as np
import pandas as pd
import pytest

from src.config import SPLIT_COUNTS
from src.make_split import SPLIT_ORDER, assign_splits

COUNTS = {"train": 600, "validation": 100, "future_dev": 130, "future_demo": 70, "test": 100}


@pytest.fixture
def encounters():
    rng = np.random.default_rng(0)
    n = sum(COUNTS.values())
    dates = pd.Timestamp("2019-01-01") + pd.to_timedelta(rng.integers(0, 1600 * 24 * 60, n), unit="min")
    return pd.DataFrame({
        "encounter_id": rng.permutation(np.arange(100_000, 100_000 + n)),
        "discharge_dt": dates,
        "readmit_30d": rng.integers(0, 2, n),
    })


def test_project_split_counts_match_notebook():
    assert list(SPLIT_COUNTS) == ["train", "validation", "future_dev", "future_demo", "test"]
    assert sum(SPLIT_COUNTS.values()) == 76_975


def test_every_row_gets_exactly_one_split_with_the_requested_counts(encounters):
    out = assign_splits(encounters, COUNTS)
    assert out["split"].notna().all()
    assert out["split"].value_counts().to_dict() == COUNTS
    assert out["encounter_id"].is_unique


def test_splits_are_in_time_order(encounters):
    out = assign_splits(encounters, COUNTS)
    assert out["discharge_dt"].is_monotonic_increasing
    for earlier, later in zip(SPLIT_ORDER, SPLIT_ORDER[1:]):
        assert (out.loc[out.split == earlier, "discharge_dt"].max()
                <= out.loc[out.split == later, "discharge_dt"].min())


def test_label_becomes_available_30_days_after_discharge(encounters):
    out = assign_splits(encounters, COUNTS)
    gap = out["label_available_dt"] - out["discharge_dt"]
    assert (gap == pd.Timedelta(days=30)).all()


def test_deterministic_regardless_of_input_order(encounters):
    a = assign_splits(encounters, COUNTS).set_index("encounter_id")["split"]
    b = assign_splits(encounters.sample(frac=1, random_state=1), COUNTS).set_index("encounter_id")["split"]
    assert a.sort_index().equals(b.sort_index())


def test_rejects_bad_input(encounters):
    with pytest.raises(ValueError):
        assign_splits(pd.concat([encounters, encounters.head(1)]), COUNTS)       # wrong row count / duplicate id
    with pytest.raises(ValueError):
        assign_splits(encounters.assign(discharge_dt=pd.NaT), COUNTS)             # no timestamps
    with pytest.raises(ValueError):
        assign_splits(encounters, {"train": 5, "test": 5})                        # counts do not match rows
