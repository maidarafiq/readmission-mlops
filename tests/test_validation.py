"""Tests for src/validation.py using tiny synthetic tables (no real data needed)."""
import json

import pandas as pd
import pytest

from src import config, validation
from src.validation import DataValidationError


def _raw_tables():
    enc = pd.DataFrame({
        "encounter_id": ["E1", "E2"], "patient_id": ["P1", "P2"], "hospital_id": ["H1", "H1"],
        "admit_dt": ["2020-01-01 08:00:00", "2020-02-01 08:00:00"],
        "discharge_dt": ["2020-01-04 08:00:00", "2020-02-03 08:00:00"],
        "admission_type": ["Emergency", None], "admission_source": ["Emergency Room", "Clinic Referral"],
        "service_line": ["Medicine", "Surgery"], "discharge_disposition": ["Home", "Hospice"],
        "admit_weight_kg": [80.0, None]})
    return {
        "index_encounters": enc,
        "patients": pd.DataFrame({"patient_id": ["P1", "P2"], "birth_year": [1950, 1980],
                                  "sex": ["F", "M"], "deprivation_index": [50.0, None]}),
        "hospitals": pd.DataFrame({"hospital_id": ["H1"], "bed_size": [200.0], "teaching_flag": [1],
                                   "urban_rural": ["Urban"], "ownership": ["Nonprofit"]}),
        "train": pd.DataFrame({"encounter_id": ["E1", "E2"], "readmit_30d": [0, 1]}),
        "vitals": pd.DataFrame({"encounter_id": ["E1"], "vital_type": ["HR"], "value": [70.0]}),
        "lab_results": pd.DataFrame({"encounter_id": ["E1"], "lab_name": ["Sodium"], "value": [138.0]}),
        "unit_transfers": pd.DataFrame({"encounter_id": ["E1"], "unit": ["ED"]}),
        "prior_utilization": pd.DataFrame({"patient_id": ["P1"], "visit_type": ["ED"]}),
        "medications": pd.DataFrame({"encounter_id": ["E1"], "route": ["PO"]}),
        "procedures": pd.DataFrame({"encounter_id": ["E1"], "code_type": ["CPT"]}),
        "diagnoses": pd.DataFrame({"encounter_id": ["E1"], "icd10_code": ["N17.9"], "is_primary": [1]}),
        "discharge_planning": pd.DataFrame({"encounter_id": ["E1"]}),
    }


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    def write(tables):
        for name, df in tables.items():
            df.to_csv(tmp_path / f"{name}.csv", index=False)
    write(_raw_tables())
    monkeypatch.setattr(validation, "RAW", tmp_path)
    return tmp_path, write


def test_valid_raw_passes(raw_dir):
    assert validation.validate_raw(verbose=False)["index_encounters"] == 2


def test_duplicate_encounter_id_fails(raw_dir):
    path, write = raw_dir
    t = _raw_tables()
    t["index_encounters"].loc[1, "encounter_id"] = "E1"
    write(t)
    with pytest.raises(DataValidationError, match="encounter_id"):
        validation.validate_raw(verbose=False)


def test_bad_label_fails(raw_dir):
    path, write = raw_dir
    t = _raw_tables()
    t["train"].loc[0, "readmit_30d"] = 2
    write(t)
    with pytest.raises(DataValidationError, match="readmit_30d"):
        validation.validate_raw(verbose=False)


def test_discharge_before_admit_fails(raw_dir):
    path, write = raw_dir
    t = _raw_tables()
    t["index_encounters"].loc[0, "discharge_dt"] = "2019-12-01 08:00:00"
    write(t)
    with pytest.raises(DataValidationError, match="admit_dt is after"):
        validation.validate_raw(verbose=False)


def test_orphan_foreign_key_fails(raw_dir):
    path, write = raw_dir
    t = _raw_tables()
    t["vitals"].loc[0, "encounter_id"] = "E999"
    write(t)
    with pytest.raises(DataValidationError, match="no match in index_encounters"):
        validation.validate_raw(verbose=False)


def test_out_of_range_vital_fails(raw_dir):
    path, write = raw_dir
    t = _raw_tables()
    t["vitals"].loc[0, "value"] = 9999.0
    write(t)
    with pytest.raises(DataValidationError, match="vitals"):
        validation.validate_raw(verbose=False)


def test_missing_file_and_column_fail(raw_dir):
    path, write = raw_dir
    (path / "hospitals.csv").unlink()
    with pytest.raises(DataValidationError, match="missing raw file"):
        validation.validate_raw(verbose=False)
    t = _raw_tables()
    t["patients"] = t["patients"].drop(columns=["sex"])
    write(t)
    with pytest.raises(DataValidationError, match="missing columns"):
        validation.validate_raw(verbose=False)


# ---------------- feature tables ----------------
def _feature_setup(tmp_path, monkeypatch):
    cols = ["age", "los_days", "sex"]
    schema = {"feature_columns": cols, "excluded_columns": ["patient_id"],
              "dtypes": {"age": "int64", "los_days": "float64", "sex": "category"}}
    (tmp_path / "feature_schema.json").write_text(json.dumps(schema))
    monkeypatch.setattr(config, "FEATURE_SCHEMA_PATH", tmp_path / "feature_schema.json")
    monkeypatch.setattr(config, "SPLIT_COUNTS", {"a": 2, "b": 2})
    monkeypatch.setattr(config, "features_path", lambda n: tmp_path / f"{n}.parquet")
    monkeypatch.setattr(config, "labels_path", lambda n: tmp_path / f"{n}_labels.parquet")

    def write(name, ids, **over):
        X = pd.DataFrame({"age": [50, 60], "los_days": [3.0, 4.0],
                          "sex": pd.Categorical(["F", "M"])},
                         index=pd.Index(ids, name=config.ID_COLUMN))
        for k, v in over.items():
            X[k] = v
        d = pd.to_datetime(["2020-01-01", "2020-01-02"])
        y = pd.DataFrame({config.TARGET: [0, 1], "discharge_dt": d,
                          "label_available_dt": d + pd.Timedelta(days=30)}, index=X.index)
        X.to_parquet(tmp_path / f"{name}.parquet")
        y.to_parquet(tmp_path / f"{name}_labels.parquet")
    write("a", ["E1", "E2"])
    write("b", ["E3", "E4"])
    return write


def test_valid_features_pass(tmp_path, monkeypatch):
    _feature_setup(tmp_path, monkeypatch)
    assert validation.validate_features(verbose=False) == {"a": 2, "b": 2}


def test_overlapping_partitions_fail(tmp_path, monkeypatch):
    write = _feature_setup(tmp_path, monkeypatch)
    write("b", ["E2", "E4"])
    with pytest.raises(DataValidationError, match="both a and b"):
        validation.validate_features(verbose=False)


def test_target_leak_and_extra_column_fail(tmp_path, monkeypatch):
    write = _feature_setup(tmp_path, monkeypatch)
    write("b", ["E3", "E4"], **{config.TARGET: [0, 1]})
    with pytest.raises(DataValidationError, match="must not be features"):
        validation.validate_features(verbose=False)


def test_wrong_row_count_and_age_fail(tmp_path, monkeypatch):
    write = _feature_setup(tmp_path, monkeypatch)
    write("a", ["E1", "E2"], age=[50, 300])
    with pytest.raises(DataValidationError, match="age outside"):
        validation.validate_features(verbose=False)
    monkeypatch.setattr(config, "SPLIT_COUNTS", {"a": 5, "b": 2})
    with pytest.raises(DataValidationError, match="expected 5"):
        validation.validate_features(verbose=False)
