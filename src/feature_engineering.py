"""Stage 3 - Feature engineering.

This module holds everything that turns RAW booking columns into model-ready
columns:
  * add_features()      - row-wise feature engineering (no data leakage)
  * make_preprocessor() - imputing, one-hot / frequency encoding and scaling

Both are used INSIDE the final scikit-learn pipeline (see model_building.py),
so the saved model accepts raw booking data and the Streamlit app never has to
repeat any of this logic.

Running this file as a stage checks that the column lists below match what
add_features() produces and writes data/processed/feature_config.json.
"""
import json
import logging

import numpy as np
import pandas as pd
from category_encoders import CountEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import PROJECT_ROOT

logger = logging.getLogger("feature_engineering")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Column groups AFTER add_features()
ONEHOT_COLS = [
    "hotel", "meal", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type", "arrival_date_month",
]
FREQ_COLS = ["country", "agent"]
NUM_COLS = [
    "lead_time", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "booking_changes", "days_in_waiting_list",
    "adr", "required_car_parking_spaces", "total_of_special_requests",
    # engineered
    "total_guests", "total_nights", "total_previous_bookings",
    "previous_cancel_rate", "adr_per_guest", "is_family", "is_weekend_stay",
    "has_previous_booking", "total_stay_cost", "has_special_requests",
    "has_parking", "is_weekend_arrival", "is_peak_season",
]


def _agent_to_str(a):
    """agent is an ID, so treat it as a category (string), not a number."""
    if pd.isna(a):
        return "Unknown"
    try:
        return str(int(float(a)))
    except (TypeError, ValueError):
        return str(a)


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Takes the raw booking columns and returns the model-ready columns.
    Every feature is row-wise, so there is no data leakage."""
    X = X.copy()

    # ---- basic cleaning ----
    X["children"] = X["children"].fillna(0)
    X["country"] = X["country"].fillna("Unknown")
    X["agent"] = X["agent"].apply(_agent_to_str)

    # ---- requested features ----
    X["total_guests"] = X["adults"] + X["children"] + X["babies"]
    X["total_nights"] = X["stays_in_weekend_nights"] + X["stays_in_week_nights"]
    X["total_previous_bookings"] = (
        X["previous_cancellations"] + X["previous_bookings_not_canceled"]
    )
    X["previous_cancel_rate"] = (
        X["previous_cancellations"] /
        X["total_previous_bookings"].replace(0, np.nan)
    ).fillna(0)
    X["adr_per_guest"] = (
        X["adr"] / X["total_guests"].replace(0, np.nan)
    ).fillna(0)
    X["is_family"] = ((X["children"] + X["babies"]) > 0).astype(int)
    X["is_weekend_stay"] = (X["stays_in_weekend_nights"] > 0).astype(int)
    X["has_previous_booking"] = (X["total_previous_bookings"] > 0).astype(int)

    # ---- extra features ----
    X["total_stay_cost"] = X["adr"] * X["total_nights"]
    X["has_special_requests"] = (X["total_of_special_requests"] > 0).astype(int)
    X["has_parking"] = (X["required_car_parking_spaces"] > 0).astype(int)

    month_map = {m: i for i, m in enumerate(MONTHS, start=1)}
    arrival_date = pd.to_datetime(
        dict(year=X["arrival_date_year"],
             month=X["arrival_date_month"].map(month_map),
             day=X["arrival_date_day_of_month"]),
        errors="coerce",
    )
    X["is_weekend_arrival"] = arrival_date.dt.day_of_week.isin([5, 6]).astype(int)
    X["is_peak_season"] = X["arrival_date_month"].isin(
        ["June", "July", "August"]).astype(int)

    # The data only covers 2015-2017, so the year would not generalise
    return X.drop(columns=["arrival_date_year"])


def make_preprocessor(dense: bool = False) -> ColumnTransformer:
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    onehot_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
    ])
    freq_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", CountEncoder(normalize=True, handle_unknown="value",
                                 handle_missing="value")),
    ])
    return ColumnTransformer(
        [("num", num_pipeline, NUM_COLS),
         ("ohe", onehot_pipeline, ONEHOT_COLS),
         ("freq", freq_pipeline, FREQ_COLS)],
        remainder="drop",
    )


def main() -> None:
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    featured = add_features(train.drop(columns="is_canceled").head(2000))

    # Safety check: every engineered column must be handled by an encoder
    expected = set(NUM_COLS) | set(ONEHOT_COLS) | set(FREQ_COLS)
    if expected != set(featured.columns):
        raise AssertionError(
            "Column lists are out of sync with add_features(): "
            f"only in lists={sorted(expected - set(featured.columns))}, "
            f"only in features={sorted(set(featured.columns) - expected)}"
        )

    config = {"num_cols": NUM_COLS, "onehot_cols": ONEHOT_COLS, "freq_cols": FREQ_COLS}
    with open(PROCESSED_DIR / "feature_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    logger.info("Feature check passed: %s numeric, %s one-hot, %s frequency columns",
                len(NUM_COLS), len(ONEHOT_COLS), len(FREQ_COLS))


if __name__ == "__main__":
    main()
