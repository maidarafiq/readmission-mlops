"""Shared test fixtures."""
import numpy as np
import pandas as pd
import pytest

from src.config import CAT_COLS


def make_dataset(n=1500, seed=0, n_num=12):
    """Small synthetic dataset with the project's 16 categorical columns plus numeric ones.

    The label depends on a few columns so models can learn something (AUC well above 0.5).
    """
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"num_{i}": rng.normal(size=n) for i in range(n_num)},
                     index=pd.Index([f"E{100000 + i}" for i in range(n)], name="encounter_id"))
    X.loc[rng.random(n) < 0.1, "num_0"] = np.nan
    for j, c in enumerate(CAT_COLS):
        levels = [f"{c}_{k}" for k in range(3 + j % 3)]
        X[c] = pd.Categorical(rng.choice(levels, n), categories=levels)
    logit = -2.2 + 0.9 * X["num_1"] + 0.6 * X["num_2"].fillna(0) + 0.5 * (X["sex"] == "sex_0")
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), index=X.index, name="readmit_30d")
    return X, y


@pytest.fixture(scope="session")
def dataset():
    return make_dataset()
