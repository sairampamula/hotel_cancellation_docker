"""Stage 4 - Model building.

For each of the five algorithms:
  1. tune hyperparameters with Optuna (stratified CV, optimising F1)
  2. log every Optuna trial to MLflow as a child run
  3. fit the final pipeline (features -> encoding/scaling -> classifier)
  4. save it to models/<name>.pkl

Test-set scoring happens in the next stage (model_evaluation.py).
"""
import json
import logging
import os
import time
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
warnings.filterwarnings("ignore")

import cloudpickle
import mlflow
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src import PROJECT_ROOT, load_params, mlflow_tracking_uri
from src import feature_engineering
from src.feature_engineering import add_features, make_preprocessor

logger = logging.getLogger("model_building")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Store add_features() INSIDE the pickle, so the saved model is self-contained
# and the Streamlit / Docker app does not need the src/ package to load it.
cloudpickle.register_pickle_by_value(feature_engineering)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


# ---------------------------------------------------------------------
# Optuna search spaces + estimators
# ---------------------------------------------------------------------
def suggest_params(trial, name):
    if name == "Logistic_Regression":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if name == "Decision_Tree":
        return {
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
            "max_depth": trial.suggest_int("max_depth", 3, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 50),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if name == "Random_Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 8, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced_subsample"]),
        }
    if name == "SVM":
        return {
            "C": trial.suggest_float("C", 0.1, 20, log=True),
            "gamma": trial.suggest_float("gamma", 1e-3, 1e-1, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if name == "Naive_Bayes":
        return {
            "var_smoothing": trial.suggest_float("var_smoothing", 1e-11, 1.0, log=True),
        }
    raise ValueError(f"Unknown model: {name}")


def make_estimator(name, p, random_state):
    if name == "Logistic_Regression":
        return LogisticRegression(C=p["C"], class_weight=p["class_weight"],
                                  max_iter=1000, random_state=random_state)
    if name == "Decision_Tree":
        return DecisionTreeClassifier(
            criterion=p["criterion"], max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"],
            min_samples_leaf=p["min_samples_leaf"],
            class_weight=p["class_weight"], random_state=random_state)
    if name == "Random_Forest":
        return RandomForestClassifier(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"],
            min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"], class_weight=p["class_weight"],
            n_jobs=-1, random_state=random_state)
    if name == "SVM":
        return SVC(kernel="rbf", C=p["C"], gamma=p["gamma"],
                   class_weight=p["class_weight"], random_state=random_state)
    if name == "Naive_Bayes":
        return GaussianNB(var_smoothing=p["var_smoothing"])
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name, params, dense, random_state):
    """raw booking columns -> features -> encoding/scaling -> classifier"""
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("preprocessor", make_preprocessor(dense=dense)),
        ("classifier", make_estimator(name, params, random_state)),
    ])


def sample_rows(X, y, n, random_state):
    if n is None or n >= len(X):
        return X, y
    X_s, _, y_s, _ = train_test_split(X, y, train_size=n, stratify=y,
                                      random_state=random_state)
    return X_s, y_s


def trial_logger(name):
    """Logs every Optuna trial as a child run under the model's parent run."""
    def _callback(study, trial):
        if trial.value is None:
            return
        with mlflow.start_run(run_name=f"{name}_trial_{trial.number}", nested=True):
            mlflow.log_params(trial.params)
            mlflow.log_metric("cv_f1", trial.value)
            mlflow.set_tag("trial_of", name)
    return _callback


def main() -> None:
    params = load_params("model_building")
    mlflow_params = load_params("mlflow")
    rs = params["random_state"]

    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    X_train = train.drop(columns="is_canceled")
    y_train = train["is_canceled"]
    logger.info("Training data: %s rows", len(X_train))

    mlflow.set_tracking_uri(mlflow_tracking_uri(mlflow_params))
    mlflow.set_experiment(mlflow_params["experiment_name"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    skf = StratifiedKFold(n_splits=params["cv_folds"], shuffle=True, random_state=rs)

    summary = []
    for model_id, (name, cfg) in enumerate(params["models"].items()):
        logger.info("=== %s: tuning (%s trials) ===", name, cfg["n_trials"])
        use_svm_rows = cfg["sample"] == "svm"
        tune_rows = params["svm_sample_size"] if use_svm_rows else params["tune_sample_size"]
        fit_rows = params["svm_sample_size"] if use_svm_rows else None

        with mlflow.start_run(run_name=name) as run:
            # ---- Optuna search ----
            X_tune, y_tune = sample_rows(X_train, y_train, tune_rows, rs)

            def objective(trial):
                pipe = build_pipeline(name, suggest_params(trial, name),
                                      cfg["dense"], rs)
                return cross_val_score(pipe, X_tune, y_tune, scoring="f1",
                                       cv=skf, n_jobs=cfg["cv_jobs"]).mean()

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=rs),
            )
            t0 = time.time()
            study.optimize(objective, n_trials=cfg["n_trials"],
                           callbacks=[trial_logger(name)])
            tuning_time = time.time() - t0
            best_params = study.best_params
            logger.info("Best CV F1: %.4f | params: %s", study.best_value, best_params)

            # ---- final fit with the best parameters ----
            X_fit, y_fit = sample_rows(X_train, y_train, fit_rows, rs)
            pipe = build_pipeline(name, best_params, cfg["dense"], rs)
            t0 = time.time()
            pipe.fit(X_fit, y_fit)
            train_time = time.time() - t0

            train_pred = pipe.predict(X_fit)
            record = {
                "model": name,
                "model_id": model_id,
                "run_id": run.info.run_id,
                "best_params": best_params,
                "n_trials": cfg["n_trials"],
                "tuning_rows": len(X_tune),
                "fit_rows": len(X_fit),
                "cv_f1": study.best_value,
                "train_accuracy": accuracy_score(y_fit, train_pred),
                "train_f1": f1_score(y_fit, train_pred),
                "tuning_time": tuning_time,
                "train_time": train_time,
            }

            # ---- save the fitted pipeline + log tuning info to MLflow ----
            payload = cloudpickle.dumps(pipe)
            record["model_size_bytes"] = len(payload)
            (MODELS_DIR / f"{name}.pkl").write_bytes(payload)

            mlflow.log_params(best_params)
            mlflow.log_params({
                "n_trials": cfg["n_trials"],
                "cv_folds": params["cv_folds"],
                "tuning_rows": len(X_tune),
                "fit_rows": len(X_fit),
                "optimized_metric": "f1",
            })
            mlflow.set_tag("model_name", name)

            logger.info("%s: train acc=%.4f | tuning %.0fs", name,
                        record["train_accuracy"], tuning_time)
            summary.append(record)

    with open(REPORTS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved %s models and reports/training_summary.json", len(summary))


if __name__ == "__main__":
    main()
