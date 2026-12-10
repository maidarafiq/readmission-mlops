"""Training with MLflow tracking and model registration. Owner: Person 2.

    python -m src.train                      # train v1 on the train partition, evaluate on validation,
                                             # register it and give it the alias "champion"
    python -m src.train --no-champion        # register but do not promote (challenger)

Reusable pieces for Person 5's retraining loop:
    evaluate(model, X, y, threshold)         -> dict of metrics
    train_and_log(X_tr, y_tr, X_va, y_va, ...) -> dict(run_id, version, metrics)
    promote(version)                         -> sets alias "champion" and exports models/champion.*

Every run logs: parameters, validation metrics, threshold analysis, the feature schema, the
dataset hash and the model itself. The registered model is "readmission-ensemble"; the
serving code always loads models/champion.joblib (exported from the registry on promotion).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    fbeta_score, precision_score, recall_score, roc_auc_score,
)

from src.config import (
    CHAMPION_ALIAS, CHAMPION_META_PATH, CHAMPION_PATH, CLASSIFICATION_THRESHOLD, FEATURE_SCHEMA_PATH,
    MLFLOW_DIR, MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI, MODEL_NAME, MODELS_DIR, TARGET,
    features_path, labels_path,
)
from src.model import LGB_PARAMS, LGB_ROUNDS, LR_PARAMS, XGB_PARAMS, ReadmissionEnsemble


# ---------------------------------------------------------------------------
# Data and evaluation
# ---------------------------------------------------------------------------

def load_partition(name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Features and labels of one partition, from data/processed/."""
    X = pd.read_parquet(features_path(name))
    y = pd.read_parquet(labels_path(name))[TARGET]
    if not X.index.equals(y.index):
        raise ValueError(f"{name}: features and labels are not aligned")
    return X, y


def evaluate(model, X, y, threshold: float = CLASSIFICATION_THRESHOLD, probs=None) -> dict:
    """Ranking, calibration and threshold metrics on one labelled partition."""
    p = model.predict_proba(X)[:, 1] if probs is None else probs
    flag = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "mean_predicted": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, flag, zero_division=0)),
        "recall": float(recall_score(y, flag, zero_division=0)),
        "f1": float(f1_score(y, flag, zero_division=0)),
        "f2": float(fbeta_score(y, flag, beta=2, zero_division=0)),
        "accuracy": float(accuracy_score(y, flag)),
        "flagged_rate": float(flag.mean()),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "n": int(len(y)),
    }


def threshold_table(y, p) -> pd.DataFrame:
    rows = []
    for t in np.arange(0.01, 1.0, 0.01):
        m = evaluate(None, None, y, threshold=float(t), probs=p)
        rows.append({k: m[k] for k in ("threshold", "precision", "recall", "f1", "f2", "flagged_rate", "tp", "fp", "fn")})
    return pd.DataFrame(rows).round(4)


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------

def setup_mlflow() -> MlflowClient:
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    # Keep run files in MLFLOW_DIR (mounted into the containers). Without this, MLflow writes
    # to ./mlruns under the current folder, which the containers' user cannot create in /app.
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=(MLFLOW_DIR / "artifacts").as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    return MlflowClient()


def train_and_log(X_train, y_train, X_val, y_val, run_name: str = "ensemble-v1",
                  tags: dict | None = None, data_info: dict | None = None,
                  threshold: float = CLASSIFICATION_THRESHOLD, sample_weight=None) -> dict:
    """Fit a ReadmissionEnsemble, log everything to MLflow and register a new model version.

    data_info: free-form facts about the data (partition names, date ranges, dataset hash)
    that are logged as parameters so a run can be traced back to its data.
    Returns {"run_id", "version", "metrics", "model"}.
    """
    setup_mlflow()
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"project": "ReadmitOps", **(tags or {})})
        mlflow.log_params({
            "model_type": "equal-weight soft-voting ensemble",
            "components": "LogisticRegression, LightGBM, XGBoost",
            "lr": json.dumps(LR_PARAMS), "lgb": json.dumps({**LGB_PARAMS, "rounds": LGB_ROUNDS}),
            "xgb": json.dumps(XGB_PARAMS), "threshold": threshold,
            "train_rows": len(X_train), "validation_rows": len(X_val), "n_features": X_train.shape[1],
            "weighted_training": sample_weight is not None,
            **{k: str(v) for k, v in (data_info or {}).items()},
        })

        t0 = time.perf_counter()
        model = ReadmissionEnsemble(threshold=threshold).fit(X_train, y_train, sample_weight=sample_weight)
        mlflow.log_metric("training_seconds", time.perf_counter() - t0)

        t0 = time.perf_counter()
        probs = model.predict_proba(X_val)[:, 1]
        mlflow.log_metric("inference_ms_per_encounter", (time.perf_counter() - t0) / len(X_val) * 1000)

        metrics = evaluate(model, X_val, y_val, threshold, probs=probs)
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items() if isinstance(v, float)})
        for name, p in model.component_probabilities(X_val).items():
            mlflow.log_metric(f"val_auc_{name.lower().replace(' ', '_')}", float(roc_auc_score(y_val, p)))

        mlflow.log_table(threshold_table(y_val, probs), "threshold_analysis.json")
        if FEATURE_SCHEMA_PATH.exists():
            mlflow.log_artifact(str(FEATURE_SCHEMA_PATH))
        mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME,
                                 serialization_format="cloudpickle")

    client = MlflowClient()
    version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'")
                  if v.run_id == run.info.run_id)
    return {"run_id": run.info.run_id, "version": version, "metrics": metrics, "model": model}


def promote(version: int, model: ReadmissionEnsemble | None = None, metrics: dict | None = None) -> None:
    """Make `version` the champion: set the registry alias and export it for serving."""
    client = setup_mlflow()
    client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, str(version))
    if model is None:
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, CHAMPION_PATH)
    mv = client.get_model_version(MODEL_NAME, str(version))
    CHAMPION_META_PATH.write_text(json.dumps({
        "model_name": MODEL_NAME, "version": int(version), "run_id": mv.run_id,
        "threshold": model.threshold, "n_features": len(model.feature_columns_),
        "feature_columns": model.feature_columns_,
        "validation_metrics": metrics, "promoted_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2))


def load_champion() -> ReadmissionEnsemble:
    """Load the exported champion (what the API and dashboard do at start-up)."""
    return joblib.load(CHAMPION_PATH)


# ---------------------------------------------------------------------------
# Entry point: train v1
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-champion", action="store_true", help="register only; do not promote")
    args = parser.parse_args()

    X_tr, y_tr = load_partition("train")
    X_va, y_va = load_partition("validation")
    tr_meta = pd.read_parquet(labels_path("train"))
    va_meta = pd.read_parquet(labels_path("validation"))
    schema = json.loads(FEATURE_SCHEMA_PATH.read_text())

    out = train_and_log(
        X_tr, y_tr, X_va, y_va, run_name="ensemble-v1", tags={"stage": "baseline"},
        data_info={
            "dataset_sha256": schema.get("dataset_sha256"),
            "train_discharge_from": tr_meta["discharge_dt"].min(),
            "train_discharge_to": tr_meta["discharge_dt"].max(),
            "training_label_cutoff": tr_meta["label_available_dt"].max(),
            "earliest_deployment": va_meta["label_available_dt"].max(),
        },
    )
    m = out["metrics"]
    print(f"\nRegistered {MODEL_NAME} version {out['version']} (run {out['run_id'][:8]})")
    print(f"validation  AUC {m['roc_auc']:.4f}  PR-AUC {m['pr_auc']:.4f}  Brier {m['brier']:.4f}  "
          f"recall@{m['threshold']:.2f} {m['recall']:.3f}  flagged {m['flagged_rate']:.1%}")
    if not args.no_champion:
        promote(out["version"], out["model"], m)
        print(f"Alias '{CHAMPION_ALIAS}' -> version {out['version']}; exported {CHAMPION_PATH.name} and {CHAMPION_META_PATH.name}")


if __name__ == "__main__":
    main()
