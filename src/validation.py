"""Data validation for the raw CSV tables and the engineered feature tables.

Pipeline position:  raw CSVs -> validate_raw() -> feature engineering
                    -> validate_features() -> versioned data (DVC) -> training.

Any failure raises DataValidationError, so a bad file stops the pipeline
before it can reach a model. Run it with:  python -m src.validation
"""
import json
import sys

import pandas as pd
import pandera.pandas as pa
from pandera import Check, Column

from src import config

RAW = config.RAW_DIR

# Allowed category values, taken from the data as delivered.
SEX = ["F", "M", "U"]
ADMISSION_TYPE = ["Elective", "Emergency", "Not Available", "Trauma", "Urgent"]
ADMISSION_SOURCE = ["Clinic Referral", "Emergency Room", "Not Available",
                    "Physician Referral", "Transfer from Hospital", "Transfer from SNF"]
SERVICE_LINE = ["Cardiology", "Medicine", "Neurology", "Oncology",
                "Orthopedics", "Pulmonology", "Surgery"]
DISPOSITION = ["Home", "Home with Home Health", "Hospice", "Inpatient Rehab",
               "Left AMA", "Not Mapped", "Other Facility", "Skilled Nursing Facility"]
VITALS = ["DBP", "HR", "RR", "SBP", "SPO2", "TEMP"]
LABS = ["Albumin", "Bnp", "Bun", "Creatinine", "Glucose", "Hba1C", "Hemoglobin",
        "Inr", "Lactate", "Potassium", "Sodium", "Troponin_I", "Wbc"]
UNITS = ["ED", "ICU", "STEPDOWN", "WARD"]
VISIT_TYPES = ["ED", "IP", "OP"]
ROUTES = ["INH", "IV", "PO", "SC"]
CODE_TYPES = ["CPT", "CPT-4"]
MAX_STAY_DAYS = 60


class DataValidationError(Exception):
    """Raised when any validation rule fails."""


def _col(dtype, *checks, nullable=False, unique=False):
    return Column(dtype, list(checks), nullable=nullable, unique=unique, coerce=True)


def _isin(values):
    return Check.isin(values)


def raw_schemas():
    """One Pandera schema per raw table: columns, types, allowed values, ranges."""
    s = {}
    s["index_encounters"] = pa.DataFrameSchema({
        "encounter_id": _col(str, unique=True),
        "patient_id": _col(str),
        "hospital_id": _col(str),
        "admit_dt": _col("datetime64[ns]"),
        "discharge_dt": _col("datetime64[ns]"),
        "admission_type": _col(str, _isin(ADMISSION_TYPE), nullable=True),
        "admission_source": _col(str, _isin(ADMISSION_SOURCE), nullable=True),
        "service_line": _col(str, _isin(SERVICE_LINE)),
        "discharge_disposition": _col(str, _isin(DISPOSITION), nullable=True),
        "admit_weight_kg": _col(float, Check.in_range(20, 400), nullable=True),
    }, checks=[
        Check(lambda d: d["admit_dt"] <= d["discharge_dt"],
              error="admit_dt is after discharge_dt"),
        Check(lambda d: (d["discharge_dt"] - d["admit_dt"]).dt.days <= MAX_STAY_DAYS,
              error=f"stay longer than {MAX_STAY_DAYS} days"),
    ], strict=False)
    s["patients"] = pa.DataFrameSchema({
        "patient_id": _col(str, unique=True),
        "birth_year": _col(int, Check.in_range(1890, 2010)),
        "sex": _col(str, _isin(SEX)),
        "deprivation_index": _col(float, Check.in_range(0, 100), nullable=True),
    }, strict=False)
    s["hospitals"] = pa.DataFrameSchema({
        "hospital_id": _col(str, unique=True),
        "bed_size": _col(float, Check.greater_than(0), nullable=True),
        "teaching_flag": _col(int, _isin([0, 1])),
        "urban_rural": _col(str, _isin(["Rural", "Suburban", "Urban"])),
        "ownership": _col(str, _isin(["For-profit", "Government", "Nonprofit"])),
    }, strict=False)
    s["train"] = pa.DataFrameSchema({
        "encounter_id": _col(str, unique=True),
        "readmit_30d": _col(int, _isin([0, 1])),
    }, strict=False)
    s["vitals"] = pa.DataFrameSchema({
        "encounter_id": _col(str),
        "vital_type": _col(str, _isin(VITALS)),
        "value": _col(float, Check.in_range(0, 300)),
    }, strict=False)
    s["lab_results"] = pa.DataFrameSchema({
        "encounter_id": _col(str),
        "lab_name": _col(str, _isin(LABS)),
        "value": _col(float, Check.greater_than_or_equal_to(0)),
    }, strict=False)
    s["unit_transfers"] = pa.DataFrameSchema({
        "encounter_id": _col(str),
        "unit": _col(str, _isin(UNITS)),
    }, strict=False)
    s["prior_utilization"] = pa.DataFrameSchema({
        "patient_id": _col(str),
        "visit_type": _col(str, _isin(VISIT_TYPES)),
    }, strict=False)
    s["medications"] = pa.DataFrameSchema({
        "encounter_id": _col(str),
        "route": _col(str, _isin(ROUTES)),
    }, strict=False)
    s["procedures"] = pa.DataFrameSchema({
        "encounter_id": _col(str),
        "code_type": _col(str, _isin(CODE_TYPES)),
    }, strict=False)
    s["diagnoses"] = pa.DataFrameSchema({
        "encounter_id": _col(str),
        "icd10_code": _col(str),
        "is_primary": _col(int, _isin([0, 1])),
    }, strict=False)
    s["discharge_planning"] = pa.DataFrameSchema({
        "encounter_id": _col(str, unique=True),
    }, strict=False)
    return s


# Which table links to which parent table, and on which key.
FOREIGN_KEYS = [
    ("index_encounters", "patient_id", "patients"),
    ("index_encounters", "hospital_id", "hospitals"),
    ("train", "encounter_id", "index_encounters"),
    ("vitals", "encounter_id", "index_encounters"),
    ("lab_results", "encounter_id", "index_encounters"),
    ("unit_transfers", "encounter_id", "index_encounters"),
    ("medications", "encounter_id", "index_encounters"),
    ("procedures", "encounter_id", "index_encounters"),
    ("diagnoses", "encounter_id", "index_encounters"),
    ("discharge_planning", "encounter_id", "index_encounters"),
    ("prior_utilization", "patient_id", "patients"),
]
DATE_COLUMNS = {"index_encounters": ["admit_dt", "discharge_dt"]}


def _read(name, schema):
    path = RAW / f"{name}.csv"
    if not path.exists():
        raise DataValidationError(f"missing raw file: {path}")
    needed = list(schema.columns)
    keys = {k for t, k, _p in FOREIGN_KEYS if t == name} | {k for _t, k, p in FOREIGN_KEYS if p == name}
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in needed if c not in header]
    if missing:
        raise DataValidationError(f"{name}.csv is missing columns: {missing}")
    cols = list(dict.fromkeys(needed + [k for k in keys if k in header]))
    return pd.read_csv(path, usecols=cols, parse_dates=DATE_COLUMNS.get(name, False))


def _summarise(err):
    """Turn a Pandera lazy-validation error into short readable lines."""
    fc = err.failure_cases
    lines = []
    for (col, check), g in fc.groupby(["column", "check"], dropna=False):
        lines.append(f"{col}: {check} ({len(g)} failing values, e.g. {g['failure_case'].iloc[0]!r})")
    return lines or [str(err)]


def validate_raw(verbose=True):
    """Check every raw CSV. Returns row counts; raises DataValidationError on failure."""
    problems, tables, counts = [], {}, {}
    for name, schema in raw_schemas().items():
        try:
            df = _read(name, schema)
        except DataValidationError as e:
            problems.append(str(e))
            continue
        try:
            tables[name] = schema.validate(df, lazy=True)
        except pa.errors.SchemaErrors as e:
            problems += [f"{name}: {line}" for line in _summarise(e)]
            tables[name] = df
        counts[name] = len(df)
    for child, key, parent in FOREIGN_KEYS:
        if child in tables and parent in tables:
            bad = ~tables[child][key].isin(tables[parent][key])
            if bad.any():
                problems.append(f"{child}.{key}: {int(bad.sum())} rows have no match in {parent}")
    if problems:
        raise DataValidationError("raw data validation failed:\n  - " + "\n  - ".join(problems))
    if verbose:
        print(f"raw data OK: {len(counts)} tables, {sum(counts.values()):,} rows checked")
    return counts


def validate_features(partitions=None, verbose=True):
    """Check each processed feature partition against feature_schema.json and its labels."""
    if not config.FEATURE_SCHEMA_PATH.exists():
        raise DataValidationError(f"missing {config.FEATURE_SCHEMA_PATH}; run src.features first")
    schema = json.loads(config.FEATURE_SCHEMA_PATH.read_text())
    expected = schema["feature_columns"]
    problems, seen_ids, rows = [], {}, {}
    for name in (partitions or config.SPLIT_COUNTS):
        fpath, lpath = config.features_path(name), config.labels_path(name)
        if not fpath.exists() or not lpath.exists():
            problems.append(f"{name}: processed files missing")
            continue
        X, y = pd.read_parquet(fpath), pd.read_parquet(lpath)
        rows[name] = len(X)
        if len(X) != config.SPLIT_COUNTS[name]:
            problems.append(f"{name}: {len(X)} rows, expected {config.SPLIT_COUNTS[name]}")
        if list(X.columns) != expected:
            diff = set(X.columns) ^ set(expected)
            problems.append(f"{name}: columns differ from feature_schema.json "
                            f"({len(diff)} differences, e.g. {sorted(diff)[:3]})"
                            if diff else f"{name}: column order differs from feature_schema.json")
        leaked = [c for c in [config.TARGET, *schema["excluded_columns"]] if c in X.columns]
        if leaked:
            problems.append(f"{name}: columns that must not be features: {leaked}")
        if not X.index.is_unique:
            problems.append(f"{name}: duplicate encounter ids")
        if X.index.name != config.ID_COLUMN:
            problems.append(f"{name}: index is {X.index.name!r}, expected {config.ID_COLUMN!r}")
        if not X.index.equals(y.index):
            problems.append(f"{name}: features and labels are not aligned")
        wrong = [c for c, d in schema["dtypes"].items() if c in X and str(X[c].dtype) != d]
        if wrong:
            problems.append(f"{name}: {len(wrong)} columns changed type, e.g. {wrong[:3]}")
        num = X.select_dtypes("number")
        if num.isin([float("inf"), float("-inf")]).any().any():
            problems.append(f"{name}: infinite values in numeric features")
        if X.isna().all().any():
            problems.append(f"{name}: columns that are completely empty: "
                            f"{X.columns[X.isna().all()].tolist()[:3]}")
        if "age" in X and not X["age"].between(0, 125).all():
            problems.append(f"{name}: age outside 0-125")
        if "los_days" in X and not (X["los_days"].between(0, MAX_STAY_DAYS)).all():
            problems.append(f"{name}: los_days outside 0-{MAX_STAY_DAYS}")
        if not y[config.TARGET].isin([0, 1]).all():
            problems.append(f"{name}: {config.TARGET} has values other than 0/1")
        delay = (y["label_available_dt"] - y["discharge_dt"]).dt.days
        if not (delay == config.LABEL_DELAY_DAYS).all():
            problems.append(f"{name}: label_available_dt is not discharge + {config.LABEL_DELAY_DAYS} days")
        seen_ids[name] = set(X.index)
    names = list(seen_ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = len(seen_ids[a] & seen_ids[b])
            if both:
                problems.append(f"{both} encounters appear in both {a} and {b}")
    if problems:
        raise DataValidationError("feature validation failed:\n  - " + "\n  - ".join(problems))
    if verbose:
        print(f"features OK: {len(rows)} partitions, {sum(rows.values()):,} rows, "
              f"{len(expected)} features each")
    return rows


if __name__ == "__main__":
    try:
        validate_raw()
        validate_features()
    except DataValidationError as e:
        print(e)
        sys.exit(1)
    print("validation passed")
