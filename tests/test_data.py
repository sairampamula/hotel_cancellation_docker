from pathlib import Path
import pandas as pd
import pytest

from src import load_params

RAW_DATA_PATH = Path("data/raw/hotel_bookings.csv")
INGESTED_DATA_PATH = Path("data/ingested/hotel_bookings.csv")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")

EXPECTED_TARGET = "is_canceled"
VALID_CLASSES = {0, 1}
REQUIRED_RAW_COLUMNS = {
    "hotel", "is_canceled", "lead_time", "arrival_date_year", "arrival_date_month",
    "arrival_date_week_number", "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "meal", "country",
    "market_segment", "distribution_channel", "is_repeated_guest",
    "previous_cancellations", "previous_bookings_not_canceled", "reserved_room_type",
    "assigned_room_type", "booking_changes", "deposit_type", "agent", "company",
    "days_in_waiting_list", "customer_type", "adr", "required_car_parking_spaces",
    "total_of_special_requests", "reservation_status", "reservation_status_date",
}


def test_raw_dataset_exists_and_valid():
    """Verify raw hotel bookings dataset exists, has expected columns and valid target."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == 119390, f"Expected 119390 rows in raw hotel_bookings, got {len(df)}"
    missing = REQUIRED_RAW_COLUMNS - set(df.columns)
    assert not missing, f"Missing columns in raw data: {sorted(missing)}"

    assert df[EXPECTED_TARGET].isnull().sum() == 0, "Null values found in target column"
    assert set(df[EXPECTED_TARGET].unique()) == VALID_CLASSES


def test_preprocessed_splits_exist_and_consistent():
    """Verify train and test sets exist, leakage columns are dropped, and splits are stratified."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    prep_params = load_params("data_preprocessing")
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    # Leakage / dropped columns must not be present
    for col in prep_params["drop_columns"]:
        assert col not in train_df.columns, f"Dropped column {col} leaked into train.csv"
        assert col not in test_df.columns, f"Dropped column {col} leaked into test.csv"

    assert list(train_df.columns) == list(test_df.columns)
    assert EXPECTED_TARGET in train_df.columns

    # ADR range filter check
    adr_min, adr_max = prep_params["adr_min"], prep_params["adr_max"]
    assert train_df["adr"].between(adr_min, adr_max).all()
    assert test_df["adr"].between(adr_min, adr_max).all()

    # Check total deduplicated & filtered rows match expected split count (86,136)
    total_rows = len(train_df) + len(test_df)
    assert total_rows == 86136, f"Expected 86136 cleaned rows across splits, got {total_rows}"

    # Verify both splits contain both classes (stratified)
    assert set(train_df[EXPECTED_TARGET].unique()) == VALID_CLASSES
    assert set(test_df[EXPECTED_TARGET].unique()) == VALID_CLASSES
