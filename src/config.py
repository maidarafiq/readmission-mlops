"""Project-wide settings. Every module imports paths and constants from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Data
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPLAY_DIR = ROOT / "data" / "replay"
SPLIT_PATH = PROCESSED_DIR / "split.csv"
SPLIT_SUMMARY_PATH = PROCESSED_DIR / "split_summary.json"

# Chronological split of the 76,975 labelled encounters (by discharge date), oldest first.
# Same counts as 01_ReadmitOps_Training_Pipeline.ipynb.
#   train / validation : build and select model v1
#   future_dev         : simulated production data used while building the monitoring
#   future_demo        : held back for the final live demo
#   test               : final untouched evaluation of the chosen model
SPLIT_COUNTS = {
    "train": 46185,
    "validation": 7698,
    "future_dev": 10000,
    "future_demo": 5395,
    "test": 7697,
}
EXPECTED_TOTAL = sum(SPLIT_COUNTS.values())  # 76,975
LABEL_DELAY_DAYS = 30  # a label is only known 30 days after discharge
ID_COLUMN = "encounter_id"
TIME_COLUMN = "discharge_dt"
FEATURE_SCHEMA_PATH = PROCESSED_DIR / "feature_schema.json"
LAB_UNIT_MAPPING_PATH = PROCESSED_DIR / "lab_unit_mapping.csv"


def features_path(split: str):
    return PROCESSED_DIR / f"{split}.parquet"


def labels_path(split: str):
    return PROCESSED_DIR / f"{split}_labels.parquet"


# Models
MODELS_DIR = ROOT / "models"
CHAMPION_PATH = MODELS_DIR / "champion.joblib"
CHAMPION_META_PATH = MODELS_DIR / "champion.json"
MODEL_NAME = "readmission-ensemble"
CLASSIFICATION_THRESHOLD = 0.10  # flag a patient when probability >= this (F2-optimal on validation)
SEED = 7

# MLflow (local SQLite store; swap for a server URL when deployed)
MLFLOW_DIR = ROOT / "mlflow"
MLFLOW_TRACKING_URI = f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "readmission-30d"
CHAMPION_ALIAS = "champion"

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


def model_label(version) -> str:
    """How a model version is written in the database and on screen: 1 -> 'v1'."""
    return f"v{int(version)}"


def risk_band(p: float) -> str:
    """Map a readmission probability to the agreed risk band."""
    if p < RISK_LOW_MAX:
        return "low"
    if p < RISK_MEDIUM_MAX:
        return "medium"
    return "high"

# Central Postgres database (built by db/hospital_db_full.sql). Override with the DATABASE_URL
# environment variable; never put a real password in the code.
import os as _os
DB_DIR = ROOT / "db"
DATABASE_URL = _os.environ.get(
    "DATABASE_URL", "postgresql+psycopg2://hospital:hospital@localhost:5432/hospital")
FEATURES_TABLE = ("features", "encounter_features")
# the SQL script calls our "validation" partition "valid"
SPLIT_DB_NAME = {"validation": "valid"}
