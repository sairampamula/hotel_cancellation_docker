"""Stage 5 - Model evaluation.

  1. score every trained model on the untouched test set
  2. add the metrics + the model itself to its MLflow run
  3. pick the best model by test F1 (-> models/best_model.pkl)
  4. copy the model chosen in params.yaml to models/final_model.pkl,
     which is the file the Streamlit app and the Docker image use
"""
import json
import logging
import os
import shutil
import time
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
warnings.filterwarnings("ignore")

import cloudpickle
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src import PROJECT_ROOT, load_params, mlflow_tracking_uri

logger = logging.getLogger("model_evaluation")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def evaluate(pipe, X_te, y_te) -> dict:
    y_pred = pipe.predict(X_te)
    try:
        score = pipe.predict_proba(X_te)[:, 1]
    except (AttributeError, NotImplementedError):
        score = pipe.decision_function(X_te)
    return {
        "test_accuracy": accuracy_score(y_te, y_pred),
        "test_precision": precision_score(y_te, y_pred),
        "test_recall": recall_score(y_te, y_pred),
        "test_f1": f1_score(y_te, y_pred),
        "test_roc_auc": roc_auc_score(y_te, score),
    }


def main() -> None:
    eval_params = load_params("model_evaluation")
    mlflow_params = load_params("mlflow")

    test = pd.read_csv(PROCESSED_DIR / "test.csv")
    X_test = test.drop(columns="is_canceled")
    y_test = test["is_canceled"]

    with open(REPORTS_DIR / "training_summary.json", encoding="utf-8") as f:
        training = json.load(f)
    with open(MODELS_DIR / "input_schema.json", encoding="utf-8") as f:
        input_schema = json.load(f)

    # A few raw rows (no missing values) so MLflow can store the input signature
    input_example = X_test.head(5).copy()
    input_example["children"] = input_example["children"].fillna(0)
    input_example["country"] = input_example["country"].fillna("Unknown")
    input_example["agent"] = input_example["agent"].fillna(0)

    mlflow.set_tracking_uri(mlflow_tracking_uri(mlflow_params))
    mlflow.set_experiment(mlflow_params["experiment_name"])

    results = []
    for rec in training:
        name = rec["model"]
        pipe = cloudpickle.loads((MODELS_DIR / f"{name}.pkl").read_bytes())

        t0 = time.time()
        metrics = evaluate(pipe, X_test, y_test)
        metrics["test_time"] = time.time() - t0
        for key in ("cv_f1", "train_accuracy", "train_f1", "tuning_time",
                    "train_time", "model_size_bytes", "model_id"):
            metrics[key] = rec[key]

        # ---- add test metrics + the model to the existing MLflow run ----
        with mlflow.start_run(run_id=rec["run_id"]):
            mlflow.log_metrics(metrics)
            mlflow.log_dict(input_schema, "input_schema.json")
            artifact = f"{name}_model"
            try:
                mlflow.sklearn.log_model(
                    sk_model=pipe, name=artifact,
                    serialization_format="cloudpickle",
                    input_example=input_example)
            except Exception as e:  # never lose a finished model over the signature
                logger.warning("signature skipped for %s: %s", name, type(e).__name__)
                mlflow.sklearn.log_model(
                    sk_model=pipe, name=artifact,
                    serialization_format="cloudpickle")

        logger.info("%s: test F1=%.4f | test acc=%.4f | train acc=%.4f", name,
                    metrics["test_f1"], metrics["test_accuracy"], metrics["train_accuracy"])
        results.append({"model": name, "run_id": rec["run_id"], **metrics})

    # ---- comparison table ----
    summary = pd.DataFrame(results).sort_values("test_f1", ascending=False)
    cols = ["model", "cv_f1", "test_f1", "test_accuracy", "test_precision",
            "test_recall", "test_roc_auc", "train_accuracy", "train_time",
            "model_size_bytes"]
    logger.info("\n--- Model comparison (best first) ---\n%s",
                summary[cols].round(4).to_string(index=False))
    summary.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # ---- best model (by test F1) ----
    best_name = summary.iloc[0]["model"]
    MlflowClient().set_tag(summary.iloc[0]["run_id"], "best_model", "true")
    shutil.copyfile(MODELS_DIR / f"{best_name}.pkl", MODELS_DIR / "best_model.pkl")

    # ---- final model used by app.py / Docker ----
    chosen = eval_params["final_model"]
    final_name = best_name if chosen == "best" else chosen
    if not (MODELS_DIR / f"{final_name}.pkl").exists():
        raise ValueError(f"final_model '{final_name}' not found. "
                         f"Use 'best' or one of: {[r['model'] for r in training]}")
    shutil.copyfile(MODELS_DIR / f"{final_name}.pkl", MODELS_DIR / "final_model.pkl")

    final_row = summary[summary["model"] == final_name].iloc[0]
    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_model_by_test_f1": best_name,
            "final_model": final_name,
            "final_test_f1": float(final_row["test_f1"]),
            "final_test_accuracy": float(final_row["test_accuracy"]),
            "final_test_roc_auc": float(final_row["test_roc_auc"]),
        }, f, indent=2)

    logger.info("Best by test F1: %s | final model for the app: %s", best_name, final_name)


if __name__ == "__main__":
    main()
