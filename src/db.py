"""Connection to the central Postgres database and the 378-column feature table.

    python -m src.db init      create the extra pipeline tables (db/20_pipeline_tables.sql)
    python -m src.db status    show row counts of the main tables

Everything that talks to the database (loader, API, monitoring, retraining) goes
through get_engine(), so the connection is set in one place (DATABASE_URL).
"""
import io
import json
import sys
from functools import lru_cache

import pandas as pd
import sqlalchemy as sa

from src import config

PG_TYPES = {"float64": "DOUBLE PRECISION", "int64": "BIGINT", "int32": "INTEGER",
            "category": "TEXT"}
COPY_CHUNK = 5000


@lru_cache(maxsize=4)
def _engine(url):
    return sa.create_engine(url, pool_pre_ping=True)


def get_engine(url=None):
    return _engine(url or config.DATABASE_URL)


def _q(name):
    """Quote an identifier. Needed because feature names such as sec_C799 are mixed case."""
    return '"' + name.replace('"', '""') + '"'


def load_schema(path=None):
    return json.loads((path or config.FEATURE_SCHEMA_PATH).read_text())


def init_pipeline_tables(engine=None):
    engine = engine or get_engine()
    with engine.begin() as con:
        for name in ("20_pipeline_tables.sql", "30_app_tables.sql"):
            con.exec_driver_sql((config.DB_DIR / name).read_text())


# ----------------------------------------------------------------- feature table
def feature_ddl(schema, db_schema=None, table=None):
    db_schema = db_schema or config.FEATURES_TABLE[0]
    table = table or config.FEATURES_TABLE[1]
    cols = [f"{_q(config.ID_COLUMN)} TEXT PRIMARY KEY"]
    for name in schema["feature_columns"]:
        cols.append(f"{_q(name)} {PG_TYPES[schema['dtypes'][name]]}")
    return f"CREATE TABLE {_q(db_schema)}.{_q(table)} (\n  " + ",\n  ".join(cols) + "\n)"


def create_features_table(schema, engine=None, db_schema=None, table=None, replace=False):
    engine = engine or get_engine()
    db_schema = db_schema or config.FEATURES_TABLE[0]
    table = table or config.FEATURES_TABLE[1]
    with engine.begin() as con:
        if replace:
            con.exec_driver_sql(f"DROP TABLE IF EXISTS {_q(db_schema)}.{_q(table)}")
        exists = con.execute(sa.text(
            "select 1 from information_schema.tables where table_schema=:s and table_name=:t"),
            {"s": db_schema, "t": table}).first()
        if not exists:
            con.exec_driver_sql(feature_ddl(schema, db_schema, table))


def write_features(X, schema, engine=None, db_schema=None, table=None):
    """Append rows of X (index = encounter_id) to the feature table using COPY (fast)."""
    engine = engine or get_engine()
    db_schema = db_schema or config.FEATURES_TABLE[0]
    table = table or config.FEATURES_TABLE[1]
    cols = [config.ID_COLUMN] + list(schema["feature_columns"])
    sql = (f"COPY {_q(db_schema)}.{_q(table)} ({', '.join(_q(c) for c in cols)}) "
           "FROM STDIN WITH (FORMAT csv)")
    X = X[schema["feature_columns"]]
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        for start in range(0, len(X), COPY_CHUNK):
            buf = io.StringIO()
            X.iloc[start:start + COPY_CHUNK].to_csv(buf, header=False, index=True)
            buf.seek(0)
            cur.copy_expert(sql, buf)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()
    return len(X)


def restore_dtypes(df, schema):
    """Give the columns read from Postgres back the exact types the model was trained on."""
    df = df.set_index(config.ID_COLUMN)
    out = {}
    for name in schema["feature_columns"]:
        want = schema["dtypes"][name]
        if want == "category":
            out[name] = pd.Categorical(df[name], categories=schema["categorical_levels"][name])
        else:
            out[name] = df[name].astype(want)
    res = pd.DataFrame(out, index=df.index)
    return res


def read_features(split=None, schema=None, engine=None, db_schema=None, table=None,
                  ids=None):
    """Feature rows as a DataFrame, in time order. split = one of config.SPLIT_COUNTS."""
    engine = engine or get_engine()
    schema = schema or load_schema()
    db_schema = db_schema or config.FEATURES_TABLE[0]
    table = table or config.FEATURES_TABLE[1]
    cols = ", ".join(f"f.{_q(c)}" for c in [config.ID_COLUMN] + list(schema["feature_columns"]))
    where, params = "", {}
    if split is not None:
        where = "WHERE s.split = :split"
        params["split"] = config.SPLIT_DB_NAME.get(split, split)
    if ids is not None:
        where += (" AND " if where else "WHERE ") + "f.encounter_id = ANY(:ids)"
        params["ids"] = list(ids)
    q = (f"SELECT {cols} FROM {_q(db_schema)}.{_q(table)} f "
         "JOIN features.encounter_split s USING (encounter_id) "
         f"{where} ORDER BY s.time_rank NULLS LAST, f.encounter_id")
    with engine.connect() as con:
        raw = pd.read_sql_query(sa.text(q), con, params=params)
    return restore_dtypes(raw, schema)


def read_labels(split, engine=None):
    """True 30-day outcome for a partition (training and evaluation only)."""
    engine = engine or get_engine()
    q = ("SELECT encounter_id, readmit_30d FROM features.encounter_split "
         "WHERE split = :split ORDER BY time_rank, encounter_id")
    with engine.connect() as con:
        df = pd.read_sql_query(sa.text(q), con,
                               params={"split": config.SPLIT_DB_NAME.get(split, split)})
    return df.set_index("encounter_id")["readmit_30d"].astype("int64")


def read_partition(split, engine=None):
    """(X, y) for one partition, ready for training or scoring."""
    X = read_features(split, engine=engine)
    y = read_labels(split, engine=engine).reindex(X.index)
    return X, y


# ----------------------------------------------------------------- command line
def status(engine=None):
    engine = engine or get_engine()
    tables = ["raw.index_encounters", "clean.encounters", "features.encounter_split",
              "features.encounter_features", "warehouse.fact_encounter",
              "mlops.prediction_log", "mlops.label_feedback", "mlops.model_registry_log",
              "mlops.monitoring_metrics", "mlops.sim_clock"]
    out = {}
    with engine.connect() as con:
        for t in tables:
            try:
                out[t] = con.execute(sa.text(f"select count(*) from {t}")).scalar()
            except sa.exc.ProgrammingError:
                con.rollback()
                out[t] = None
    return out


def main(argv=None):
    cmd = (argv or sys.argv[1:] or ["status"])[0]
    if cmd == "init":
        init_pipeline_tables()
        print("pipeline and app tables ready")
    elif cmd == "status":
        for t, n in status().items():
            print(f"{t:35s} {'missing' if n is None else f'{n:,}'}")
    else:
        sys.exit("usage: python -m src.db [init|status]")


if __name__ == "__main__":
    main()
