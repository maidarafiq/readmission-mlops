"""ReadmissionEnsemble: logistic regression + LightGBM + XGBoost. Owner: Person 2.

Replaces the plain dict in the notebook's ensemble.pkl ({"models": ..., "weights": ...})
with one object that has the scikit-learn interface (fit, predict_proba, predict), so
the API, the dashboard, the retraining loop and MLflow all call it the same way.

Hyperparameters are exactly those of 01_ReadmitOps_Training_Pipeline.ipynb (cells 20-24).

    model = ReadmissionEnsemble().fit(X_train, y_train)
    p = model.predict_proba(X)[:, 1]          # probability of 30-day readmission
    flag = model.predict(X)                   # p >= config.CLASSIFICATION_THRESHOLD
    why = model.contributions(X)              # per-feature push on the LightGBM log-odds
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CAT_COLS, CLASSIFICATION_THRESHOLD, SEED

LGB_PARAMS = {
    "objective": "binary", "learning_rate": 0.06, "num_leaves": 2, "min_child_samples": 300,
    "feature_fraction": 0.4, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10,
    "cat_smooth": 30, "min_data_per_group": 100, "verbose": -1, "n_jobs": 2, "seed": SEED,
}
LGB_ROUNDS = 700

XGB_PARAMS = {
    "n_estimators": 1000, "learning_rate": 0.06, "max_depth": 1, "min_child_weight": 10,
    "subsample": 0.8, "colsample_bytree": 0.4, "reg_lambda": 10, "tree_method": "hist",
    "enable_categorical": True, "max_cat_to_onehot": 1, "n_jobs": 2, "random_state": SEED,
}

LR_PARAMS = {"C": 0.02, "max_iter": 400}

COMPONENTS = ("Logistic Regression", "LightGBM", "XGBoost")


class ReadmissionEnsemble:
    """Equal-weight soft-voting ensemble with a fixed feature schema.

    The schema (column order and categorical levels) is learned from the training
    data in fit() and re-applied on every predict, so rows arriving from the API
    with plain strings or a different column order are handled the same way.
    """

    def __init__(self, threshold: float = CLASSIFICATION_THRESHOLD, cat_cols=CAT_COLS):
        self.threshold = threshold
        self.cat_cols = list(cat_cols)
        self.weights = {name: 1 / len(COMPONENTS) for name in COMPONENTS}

    # ---- schema handling -------------------------------------------------
    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return X with the training columns, order and categorical levels."""
        missing = [c for c in self.feature_columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"missing {len(missing)} feature columns, e.g. {missing[:5]}")
        X = X[self.feature_columns_].copy()
        for c in self.cat_cols:
            levels = self.categorical_levels_[c]
            values = X[c].astype(object)
            # A level not seen in training (a new hospital, say) becomes "missing".
            X[c] = pd.Categorical(values.where(values.isin(levels)), categories=levels)
        return X

    # ---- training --------------------------------------------------------
    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "ReadmissionEnsemble":
        """Fit all three members. sample_weight (optional) makes some rows count more, e.g. recent ones."""
        self.feature_columns_ = X.columns.tolist()
        self.categorical_levels_ = {
            c: (X[c].cat.categories.tolist() if isinstance(X[c].dtype, pd.CategoricalDtype)
                else sorted(X[c].dropna().unique().tolist()))
            for c in self.cat_cols
        }
        self.num_cols_ = [c for c in self.feature_columns_ if c not in self.cat_cols]
        Xp = self._prepare(X)

        # Logistic regression needs plain strings for the one-hot encoder.
        pre = ColumnTransformer([
            ("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
             self.num_cols_),
            ("c", make_pipeline(SimpleImputer(strategy="constant", fill_value="MISSING"),
                                OneHotEncoder(handle_unknown="ignore", min_frequency=50)),
             self.cat_cols),
        ])
        self.lr_ = make_pipeline(pre, LogisticRegression(**LR_PARAMS))
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.lr_.fit(self._for_lr(Xp), y, **({} if w is None else {"logisticregression__sample_weight": w}))

        self.lgb_ = lgb.train(LGB_PARAMS, lgb.Dataset(Xp, label=y, weight=w), num_boost_round=LGB_ROUNDS)
        self.xgb_ = xgb.XGBClassifier(**XGB_PARAMS).fit(Xp, y, sample_weight=w)
        self.classes_ = np.array([0, 1])
        return self

    def _for_lr(self, Xp: pd.DataFrame) -> pd.DataFrame:
        A = Xp.copy()
        for c in self.cat_cols:
            A[c] = A[c].astype(object)
        return A

    # ---- prediction ------------------------------------------------------
    def component_probabilities(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        Xp = self._prepare(X)
        return {
            "Logistic Regression": self.lr_.predict_proba(self._for_lr(Xp))[:, 1],
            "LightGBM": self.lgb_.predict(Xp),
            "XGBoost": self.xgb_.predict_proba(Xp)[:, 1],
        }

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Shape (n, 2): column 1 is P(readmitted within 30 days)."""
        parts = self.component_probabilities(X)
        p = sum(self.weights[k] * parts[k] for k in COMPONENTS)
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        t = self.threshold if threshold is None else threshold
        return (self.predict_proba(X)[:, 1] >= t).astype(int)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """LightGBM per-feature contributions to the log-odds (last column: bias).

        Used by the dashboard's "why was this patient flagged" view. They explain
        the LightGBM member, which has the same trees as the dominant part of the ensemble.
        """
        Xp = self._prepare(X)
        c = self.lgb_.predict(Xp, pred_contrib=True)
        return pd.DataFrame(c, index=X.index, columns=self.feature_columns_ + ["bias"])
