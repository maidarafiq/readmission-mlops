"""Load, validate and apply the monitoring thresholds. Owner: Person 5.

Usage:
    from src.monitoring.thresholds import load_thresholds, classify

    t = load_thresholds()
    classify(0.15, warn=t["input_drift"]["psi_warn"], alert=t["input_drift"]["psi_alert"])
    # -> "warn"
"""
from pathlib import Path

import yaml

THRESHOLDS_PATH = Path(__file__).with_name("thresholds.yaml")

OK, WARN, ALERT = "ok", "warn", "alert"

# (section, warn key, alert key) pairs where warn must be strictly below alert.
_WARN_ALERT_PAIRS = [
    ("model_quality", "auc_drop_warn", "auc_drop_alert"),
    ("calibration", "gap_warn", "gap_alert"),
    ("input_drift", "psi_warn", "psi_alert"),
    ("prediction_drift", "psi_warn", "psi_alert"),
    ("service", "latency_p95_ms_warn", "latency_p95_ms_alert"),
    ("service", "error_rate_warn", "error_rate_alert"),
    ("business_kpi", "high_risk_share_change_warn", "high_risk_share_change_alert"),
]

REQUIRED_SECTIONS = [
    "schedule", "model_quality", "calibration", "input_drift",
    "prediction_drift", "service", "business_kpi", "retraining",
]


class ThresholdError(ValueError):
    """Raised when thresholds.yaml is missing a value or is internally inconsistent."""


def validate(t: dict) -> dict:
    """Check that the thresholds make sense; return them unchanged if they do."""
    missing = [s for s in REQUIRED_SECTIONS if s not in t]
    if missing:
        raise ThresholdError(f"missing sections: {missing}")

    for section, warn_key, alert_key in _WARN_ALERT_PAIRS:
        try:
            warn, alert = t[section][warn_key], t[section][alert_key]
        except KeyError as e:
            raise ThresholdError(f"{section} is missing {e}") from None
        if not (isinstance(warn, (int, float)) and isinstance(alert, (int, float))):
            raise ThresholdError(f"{section}: {warn_key} and {alert_key} must be numbers")
        if not 0 <= warn < alert:
            raise ThresholdError(f"{section}: need 0 <= {warn_key} ({warn}) < {alert_key} ({alert})")

    if t["schedule"]["label_delay_days"] < 0:
        raise ThresholdError("schedule.label_delay_days must be >= 0")
    if not t["input_drift"]["key_features"]:
        raise ThresholdError("input_drift.key_features must list at least one feature")
    if t["input_drift"]["bins"] < 2:
        raise ThresholdError("input_drift.bins must be >= 2")

    unknown = set(t["retraining"]["trigger_on"]) - set(REQUIRED_SECTIONS)
    if unknown:
        raise ThresholdError(f"retraining.trigger_on has unknown sections: {sorted(unknown)}")
    return t


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict:
    """Read thresholds.yaml and validate it."""
    with open(path, encoding="utf-8") as f:
        return validate(yaml.safe_load(f))


def classify(value: float, warn: float, alert: float) -> str:
    """Return 'ok', 'warn' or 'alert' for a metric where larger means worse.

    For AUC, pass the drop (champion AUC minus current AUC), not the AUC itself.
    """
    if value is None:
        return OK
    if value >= alert:
        return ALERT
    if value >= warn:
        return WARN
    return OK
