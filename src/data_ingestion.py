"""Stage 1 - Data ingestion.

Reads the raw hotel_bookings.csv, checks that the expected columns exist,
and saves an untouched copy to data/ingested/. Cleaning happens in the next
stage, so the order of operations matches the original training script.
"""
import logging

import pandas as pd

from src import PROJECT_ROOT, load_params

logger = logging.getLogger("data_ingestion")

REQUIRED_COLUMNS = {
    "hotel", "is_canceled", "lead_time", "arrival_date_year", "arrival_date_month",
    "arrival_date_week_number", "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "meal", "country",
    "market_segment", "distribution_channel", "is_repeated_guest",
    "previous_cancellations", "previous_bookings_not_canceled", "reserved_room_type",
    "assigned_room_type", "booking_changes", "deposit_type", "agent", "company",
    "days_in_waiting_list", "customer_type", "adr", "required_car_parking_spaces",
    "total_of_special_requests", "reservation_status", "reservation_status_date",
}


def main() -> None:
    params = load_params("data_ingestion")
    raw_path = PROJECT_ROOT / params["raw_data_path"]
    out_path = PROJECT_ROOT / params["ingested_path"]

    df = pd.read_csv(raw_path)
    logger.info("Loaded raw data: %s rows x %s columns", *df.shape)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved ingested data to %s", out_path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
