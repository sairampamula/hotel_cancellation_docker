"""Stage 2 - Data preprocessing.

Row-level cleaning only (column work such as encoding and scaling lives inside
the model pipeline, so the Streamlit app can send RAW booking data):
  1. drop leakage / unusable columns
  2. drop duplicate rows
  3. remove invalid or extreme adr values
  4. stratified train/test split on the RAW columns
  5. save input_schema.json (dropdown options + number ranges for the app)
"""
import json
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import PROJECT_ROOT, load_params
from src.feature_engineering import FREQ_COLS, ONEHOT_COLS

logger = logging.getLogger("data_preprocessing")

INGESTED_PATH = PROJECT_ROOT / "data" / "ingested" / "hotel_bookings.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SCHEMA_PATH = PROJECT_ROOT / "models" / "input_schema.json"


def clean(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    df = df.drop(columns=params["drop_columns"])
    df = df.drop_duplicates()
    df = df[(df["adr"] >= params["adr_min"]) & (df["adr"] <= params["adr_max"])]
    return df


def build_input_schema(X: pd.DataFrame) -> dict:
    """Options for the Streamlit form, taken from the cleaned raw columns."""
    numeric_raw_cols = [
        c for c in X.select_dtypes(include=np.number).columns
        if c not in ("agent", "arrival_date_year")
    ]
    return {
        "input_columns": list(X.columns),
        "categorical_options": {
            c: sorted(X[c].dropna().unique().tolist())
            for c in ONEHOT_COLS + ["country"]
        },
        "agent_options": sorted(X["agent"].dropna().astype(int).unique().tolist()),
        "arrival_year_options": sorted(X["arrival_date_year"].unique().tolist()),
        "numeric_ranges": {
            c: [float(X[c].min()), float(X[c].max())] for c in numeric_raw_cols
        },
    }


def main() -> None:
    params = load_params("data_preprocessing")

    df = pd.read_csv(INGESTED_PATH)
    df = clean(df, params)
    logger.info("Cleaned data shape: %s", df.shape)

    X = df.drop(columns="is_canceled")
    y = df["is_canceled"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["test_size"],
        stratify=y,
        random_state=params["random_state"],
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(PROCESSED_DIR / "train.csv", index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(PROCESSED_DIR / "test.csv", index=False)
    logger.info("Train: %s rows | Test: %s rows", len(X_train), len(X_test))

    SCHEMA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SCHEMA_PATH, "w", encoding="utf-8") as f:
        json.dump(build_input_schema(X), f, indent=2)
    logger.info("Saved %s", SCHEMA_PATH.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
