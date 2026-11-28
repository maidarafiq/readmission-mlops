"""Input and prediction drift detection with the Population Stability Index (PSI). Owner: Person 5.

PSI compares how a variable is distributed in a reference sample (the training
data) and a current sample (e.g. this month's discharges):

    PSI = sum over bins of (current% - reference%) * ln(current% / reference%)

Bins come from the reference data only, so the current data is always judged
against what the model was trained on. Missing values get their own bin, so a
change in how often a value is missing also counts as drift.

Usage:
    from src.monitoring.drift import feature_drift, prediction_drift
    report, summary = feature_drift(train_features, month_features)
"""
import numpy as np
import pandas as pd

from src.monitoring.thresholds import ALERT, OK, WARN, classify, load_thresholds

INSUFFICIENT = "insufficient_data"
_EPS = 1e-4  # stands in for an empty bin so ln(0) never happens


def _bin_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Bin edges from the reference data (NaNs already removed).

    Few distinct values (counts, flags): one bin per value.
    Otherwise: quantile bins, merged where quantiles coincide.
    """
    values = np.unique(reference)
    if len(values) <= bins:
        inner = (values[:-1] + values[1:]) / 2
    else:
        inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.concatenate([[-np.inf], inner, [np.inf]])


def _shares(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of rows in each bin, plus a final bin for missing values."""
    missing = np.isnan(x)
    counts = np.histogram(x[~missing], edges)[0]
    shares = np.append(counts, missing.sum()) / len(x)
    return np.where(shares == 0, _EPS, shares)


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index of `current` against `reference`.

    Both may contain NaN. Returns 0.0 when the two samples are distributed identically.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("psi needs non-empty reference and current samples")
    observed = ref[~np.isnan(ref)]
    edges = _bin_edges(observed, bins) if len(observed) else np.array([-np.inf, np.inf])
    r, c = _shares(ref, edges), _shares(cur, edges)
    return float(np.sum((c - r) * np.log(c / r)))


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame,
                  features=None, thresholds: dict = None):
    """PSI for each key feature, with a status and the facts behind it.

    Returns (report, summary):
      report  - one row per feature: psi, status, mean and missing share in each sample
      summary - overall status and the features that crossed the alert line
    """
    t = (thresholds or load_thresholds())["input_drift"]
    features = list(features or t["key_features"])
    absent = [f for f in features if f not in reference or f not in current]
    if absent:
        raise KeyError(f"features not found in the data: {absent}")

    enough = len(current) >= t["min_rows"]
    rows = []
    for f in features:
        ref, cur = reference[f].astype(float), current[f].astype(float)
        value = psi(ref, cur, t["bins"]) if enough else np.nan
        rows.append({
            "feature": f,
            "psi": round(value, 4) if enough else np.nan,
            "status": classify(value, t["psi_warn"], t["psi_alert"]) if enough else INSUFFICIENT,
            "ref_mean": ref.mean(), "cur_mean": cur.mean(),
            "ref_missing": ref.isna().mean(), "cur_missing": cur.isna().mean(),
        })
    report = pd.DataFrame(rows).sort_values("psi", ascending=False, na_position="last")

    alerted = report.loc[report.status == ALERT, "feature"].tolist()
    warned = report.loc[report.status == WARN, "feature"].tolist()
    if not enough:
        overall = INSUFFICIENT
    elif len(alerted) >= t["alert_if_n_features"]:
        overall = ALERT
    elif alerted or warned:
        overall = WARN
    else:
        overall = OK
    summary = {
        "status": overall, "rows_reference": len(reference), "rows_current": len(current),
        "alert_features": alerted, "warn_features": warned,
        "max_psi": None if not enough else float(report.psi.max()),
    }
    return report.reset_index(drop=True), summary


def prediction_drift(reference_probs, current_probs, thresholds: dict = None) -> dict:
    """PSI of the model's predicted probabilities. Needs no labels, so it is the earliest warning."""
    t = (thresholds or load_thresholds())["prediction_drift"]
    value = psi(reference_probs, current_probs, bins=10)
    return {
        "psi": round(value, 4),
        "status": classify(value, t["psi_warn"], t["psi_alert"]),
        "ref_mean_prob": float(np.nanmean(reference_probs)),
        "cur_mean_prob": float(np.nanmean(current_probs)),
    }
