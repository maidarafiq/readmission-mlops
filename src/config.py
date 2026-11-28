"""Project-wide settings. Every module imports paths and constants from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Data
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FEATURES_PATH = PROCESSED_DIR / "features.parquet"
REPLAY_DIR = ROOT / "data" / "replay"

# Models
MODELS_DIR = ROOT / "models"
CHAMPION_PATH = MODELS_DIR / "champion.joblib"
CHAMPION_META_PATH = MODELS_DIR / "champion.json"
MODEL_NAME = "readmission-ensemble"

# Monitoring
MONITORING_DB = ROOT / "monitoring" / "predictions.db"

# Features
DROP_COLS = ["patient_id", "attending_id", "discharge_dt", "zip3"]
CAT_COLS = [
    "sex", "race", "language", "marital", "insurance", "admission_type",
    "admission_source", "discharge_disposition", "service_line", "att_specialty",
    "hosp_urban", "hosp_owner", "hospital_id", "dx_primary",
    "dx_primary_chapter", "ut_last_unit",
]
TARGET = "readmit_30d"
N_JOBS = -1

# Risk bands (see docs/api_contract.md)
RISK_LOW_MAX = 0.10
RISK_MEDIUM_MAX = 0.25


def risk_band(p: float) -> str:
    """Map a readmission probability to the agreed risk band."""
    if p < RISK_LOW_MAX:
        return "low"
    if p < RISK_MEDIUM_MAX:
        return "medium"
    return "high"
