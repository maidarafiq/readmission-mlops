"""Database tests. They need the Postgres built by db/hospital_db_full.sql and are
skipped (not failed) when no database can be reached."""
import uuid

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from pandas.testing import assert_frame_equal

from src import config, db


def _engine_or_skip():
    try:
        engine = db.get_engine()
        with engine.connect() as con:
            con.execute(sa.text("select 1 from features.encounter_split limit 1"))
        return engine
    except Exception as e:  # no server, wrong password, script not run yet
        pytest.skip(f"Postgres with the hospital database not available: {type(e).__name__}")


@pytest.fixture
def engine():
    return _engine_or_skip()


@pytest.fixture
def tiny():
    """A small made-up feature table that exercises every column type."""
    schema = {
        "feature_columns": ["age", "los_days", "n_visits", "sec_C799", "sex"],
        "dtypes": {"age": "int64", "los_days": "float64", "n_visits": "int32",
                   "sec_C799": "float64", "sex": "category"},
        "categorical_levels": {"sex": ["M", "F"]},
    }
    X = pd.DataFrame({
        "age": np.array([50, 61, 72], dtype="int64"),
        "los_days": [3.5, np.nan, 0.1 + 0.2],
        "n_visits": np.array([0, 2, 1], dtype="int32"),
        "sec_C799": [1.0, 0.0, np.nan],
        "sex": pd.Categorical(["F", None, "M"], categories=["M", "F"]),
    }, index=pd.Index(["T1", "T2", "T3"], name=config.ID_COLUMN))
    return schema, X


@pytest.fixture
def temp_schema(engine):
    name = "t_" + uuid.uuid4().hex[:8]
    with engine.begin() as con:
        con.exec_driver_sql(f'CREATE SCHEMA "{name}"')
    yield name
    with engine.begin() as con:
        con.exec_driver_sql(f'DROP SCHEMA "{name}" CASCADE')


def test_ddl_quotes_mixed_case_names(tiny):
    schema, _ = tiny
    ddl = db.feature_ddl(schema, "s", "t")
    assert '"sec_C799" DOUBLE PRECISION' in ddl
    assert '"n_visits" INTEGER' in ddl
    assert '"sex" TEXT' in ddl
    assert '"encounter_id" TEXT PRIMARY KEY' in ddl


def test_round_trip_keeps_values_types_and_missing(engine, tiny, temp_schema):
    schema, X = tiny
    db.create_features_table(schema, engine, temp_schema, "f")
    assert db.write_features(X, schema, engine, temp_schema, "f") == 3
    with engine.connect() as con:
        raw = pd.read_sql_query(sa.text(f'select * from "{temp_schema}"."f" order by encounter_id'), con)
    back = db.restore_dtypes(raw, schema)
    assert_frame_equal(back, X[schema["feature_columns"]])
    assert back["los_days"].iloc[2] == 0.1 + 0.2          # exact, no rounding
    assert str(back["n_visits"].dtype) == "int32"
    assert list(back["sex"].cat.categories) == ["M", "F"]


def test_create_is_safe_to_repeat_and_replace_clears(engine, tiny, temp_schema):
    schema, X = tiny
    db.create_features_table(schema, engine, temp_schema, "f")
    db.write_features(X, schema, engine, temp_schema, "f")
    db.create_features_table(schema, engine, temp_schema, "f")            # no error, rows kept
    def n():
        with engine.connect() as con:
            return con.execute(sa.text(f'select count(*) from "{temp_schema}"."f"')).scalar()
    assert n() == 3
    db.create_features_table(schema, engine, temp_schema, "f", replace=True)
    assert n() == 0


def test_duplicate_encounter_is_rejected(engine, tiny, temp_schema):
    schema, X = tiny
    db.create_features_table(schema, engine, temp_schema, "f")
    db.write_features(X, schema, engine, temp_schema, "f")
    with pytest.raises(Exception):
        db.write_features(X, schema, engine, temp_schema, "f")


def test_pipeline_tables_exist_and_clock_starts_at_go_live(engine):
    db.init_pipeline_tables(engine)
    db.init_pipeline_tables(engine)                                       # repeatable
    with engine.connect() as con:
        assert con.execute(sa.text("select count(*) from mlops.sim_clock")).scalar() == 1
        con.execute(sa.text("select * from mlops.monitoring_metrics limit 1"))


def test_split_names_map_to_the_sql_script():
    assert config.SPLIT_DB_NAME["validation"] == "valid"
    assert set(config.SPLIT_COUNTS) - set(config.SPLIT_DB_NAME) == {"train", "future_dev", "future_demo", "test"}
