"""Stage 5 - Model evaluation & multi-criteria champion selection.

  1. score every trained model on the untouched test set
  2. add the metrics + the model itself to its MLflow run
  3. compute multi-criteria scores (F1, CV F1, ROC-AUC, size, speed, generalization)
  4. pick best by test F1 (-> models/best_model.pkl) and champion by multi-criteria
  5. copy the selected model to models/final_model.pkl for app.py / Docker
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
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src import PROJECT_ROOT, load_params, mlflow_tracking_uri

logger = logging.getLogger("model_evaluation")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _minmax_norm(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    s = series.astype(float)
    span = s.max() - s.min()
    if span == 0 or pd.isna(span):
        return pd.Series(1.0, index=s.index)
    norm = (s - s.min()) / span
    return norm if higher_is_better else (1.0 - norm)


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


def score_and_select_champion(summary: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Rank models by benchmark scores including model size and build model_selection.json."""
    df = summary.copy()
    df["overfit_gap"] = (df["train_f1"] - df["test_f1"]).astype(float)
    df["model_size_mb"] = (df["model_size_bytes"] / (1024 * 1024)).astype(float)

    df["multi_criteria_score"] = (
        0.35 * _minmax_norm(df["test_f1"], higher_is_better=True)
        + 0.20 * _minmax_norm(df["cv_f1"], higher_is_better=True)
        + 0.15 * _minmax_norm(df["test_roc_auc"], higher_is_better=True)
        + 0.10 * _minmax_norm(df["test_accuracy"], higher_is_better=True)
        + 0.20 * _minmax_norm(df["model_size_mb"], higher_is_better=False)
    )

    df = df.sort_values(["multi_criteria_score", "test_f1"], ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)

    champ = df.iloc[0]
    best_f1_row = df.sort_values("test_f1", ascending=False).iloc[0]

    explanation = (
        f"{champ['model'].replace('_', ' ')} selected as production Champion "
        f"(score {champ['multi_criteria_score']:.3f}) balancing Test F1 ({champ['test_f1']:.4f}), "
        f"CV F1 ({champ['cv_f1']:.4f}), ROC-AUC ({champ['test_roc_auc']:.4f}), "
        f"Accuracy ({champ['test_accuracy']:.4f}), and compact model size ({champ['model_size_mb']:.3f} MB)."
    )
    if best_f1_row["model"] != champ["model"]:
        explanation += (
            f" Highest raw F1 candidate is {best_f1_row['model'].replace('_', ' ')} "
            f"({best_f1_row['test_f1']:.4f} F1, {best_f1_row['model_size_mb']:.2f} MB)."
        )

    selection = {
        "champion": {
            "model_name": champ["model"],
            "display_name": champ["model"].replace("_", " "),
            "rank": int(champ["rank"]),
            "multi_criteria_score": round(float(champ["multi_criteria_score"]), 4),
            "criteria": {
                "cv_f1": round(float(champ["cv_f1"]), 4),
                "test_f1": round(float(champ["test_f1"]), 4),
                "test_accuracy": round(float(champ["test_accuracy"]), 4),
                "test_roc_auc": round(float(champ["test_roc_auc"]), 4),
                "overfit_gap": round(float(champ["overfit_gap"]), 4),
                "model_size_mb": round(float(champ["model_size_mb"]), 3),
                "prediction_time_ms": round(float(champ["test_time"]) * 1000.0, 2),
            },
            "explanation": explanation,
        },
        "best_by_test_f1": best_f1_row["model"],
    }
    return df, selection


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
            except Exception as e:
                logger.warning("signature skipped for %s: %s", name, type(e).__name__)
                mlflow.sklearn.log_model(
                    sk_model=pipe, name=artifact,
                    serialization_format="cloudpickle")

        logger.info("%s: test F1=%.4f | test acc=%.4f | size=%.2f MB", name,
                    metrics["test_f1"], metrics["test_accuracy"],
                    metrics["model_size_bytes"] / (1024 * 1024))
        results.append({"model": name, "run_id": rec["run_id"], **metrics})

    # ---- multi-criteria comparison table & champion selection ----
    summary, selection = score_and_select_champion(pd.DataFrame(results))
    cols = ["rank", "model", "cv_f1", "test_f1", "test_accuracy", "test_precision",
            "test_recall", "test_roc_auc", "overfit_gap", "model_size_mb",
            "multi_criteria_score"]
    logger.info("\n--- Multi-Criteria Model Benchmark (Champion first) ---\n%s",
                summary[cols].round(4).to_string(index=False))
    summary.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    with open(REPORTS_DIR / "model_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)

    # ---- best model by raw test F1 ----
    best_name = selection["best_by_test_f1"]
    best_run_id = summary[summary["model"] == best_name].iloc[0]["run_id"]
    MlflowClient().set_tag(best_run_id, "best_model", "true")
    shutil.copyfile(MODELS_DIR / f"{best_name}.pkl", MODELS_DIR / "best_model.pkl")

    # ---- champion / final model used by app.py & Docker ----
    champion_name = selection["champion"]["model_name"]
    champ_run_id = summary[summary["model"] == champion_name].iloc[0]["run_id"]
    MlflowClient().set_tag(champ_run_id, "champion_model", "true")

    chosen = eval_params["final_model"]
    if chosen == "champion":
        final_name = champion_name
    elif chosen == "best":
        final_name = best_name
    else:
        final_name = chosen

    if not (MODELS_DIR / f"{final_name}.pkl").exists():
        raise ValueError(f"final_model '{final_name}' not found. "
                         f"Use 'champion', 'best', or one of: {[r['model'] for r in training]}")
    shutil.copyfile(MODELS_DIR / f"{final_name}.pkl", MODELS_DIR / "final_model.pkl")

    final_row = summary[summary["model"] == final_name].iloc[0]
    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_model_by_test_f1": best_name,
            "champion_model": champion_name,
            "final_model": final_name,
            "final_test_f1": float(final_row["test_f1"]),
            "final_test_accuracy": float(final_row["test_accuracy"]),
            "final_test_roc_auc": float(final_row["test_roc_auc"]),
            "final_model_size_mb": round(float(final_row["model_size_mb"]), 3),
        }, f, indent=2)

    logger.info("Champion: %s | Best by test F1: %s | Final model for app: %s",
                champion_name, best_name, final_name)


if __name__ == "__main__":
    main()
