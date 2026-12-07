"""Load the five processed feature partitions into Postgres and check them.

    python -m src.load_features            load (replaces the table contents) and verify
    python -m src.load_features --verify   only compare the database with the parquet files

Run order:  src.make_split -> src.features -> src.validation -> src.load_features
"""
import argparse
import sys
import time

import pandas as pd
from pandas.testing import assert_frame_equal

from src import config, db, validation


def load(replace=True):
    schema = db.load_schema()
    engine = db.get_engine()
    db.init_pipeline_tables(engine)
    db.create_features_table(schema, engine, replace=replace)
    total = 0
    for name in config.SPLIT_COUNTS:
        t = time.time()
        X = pd.read_parquet(config.features_path(name))
        n = db.write_features(X, schema, engine)
        total += n
        print(f"  {name:12s} {n:>7,} rows  ({time.time() - t:.0f}s)")
    return total


def verify(check_model=True):
    """The database must hand back exactly what is in the parquet files."""
    schema = db.load_schema()
    engine = db.get_engine()
    problems = []
    for name in config.SPLIT_COUNTS:
        X_pq = pd.read_parquet(config.features_path(name))
        y_pq = pd.read_parquet(config.labels_path(name))[config.TARGET]
        X_db, y_db = db.read_partition(name, engine)
        try:
            assert_frame_equal(X_db, X_pq[schema["feature_columns"]], check_freq=False)
        except AssertionError as e:
            problems.append(f"{name}: features differ from parquet: {str(e)[:200]}")
        if not y_db.equals(y_pq.reindex(y_db.index).astype("int64")) or len(y_db) != len(y_pq):
            problems.append(f"{name}: labels differ from parquet")
        print(f"  {name:12s} {len(X_db):>7,} rows  identical to parquet: "
              f"{not any(p.startswith(name) for p in problems)}")
    if check_model and config.CHAMPION_PATH.exists():
        from sklearn.metrics import roc_auc_score
        from src.train import load_champion
        model = load_champion()
        X, y = db.read_partition("validation", engine)
        auc = roc_auc_score(y, model.predict_proba(X)[:, 1])
        print(f"  champion AUC on validation read from the database: {auc:.4f}")
    if problems:
        raise validation.DataValidationError("database check failed:\n  - " + "\n  - ".join(problems))
    print("database matches the processed files")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="only verify, do not load")
    a = ap.parse_args()
    try:
        if not a.verify:
            print(f"loading into {config.FEATURES_TABLE[0]}.{config.FEATURES_TABLE[1]} ...")
            load()
        verify()
    except validation.DataValidationError as e:
        print(e)
        sys.exit(1)
