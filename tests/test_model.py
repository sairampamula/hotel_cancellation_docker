import json
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import pytest

MODEL_PATH = Path("models/final_model.pkl")
SCHEMA_PATH = Path("models/input_schema.json")
VALID_CLASSES = {0, 1}


def _make_booking_row(**overrides) -> dict:
    row = {
        "hotel": "City Hotel",
        "lead_time": 30,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_week_number": 28,
        "arrival_date_day_of_month": 15,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "booking_changes": 0,
        "deposit_type": "No Deposit",
        "agent": 9.0,
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 110.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
    }
    row.update(overrides)
    return row


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    with open(MODEL_PATH, "rb") as f:
        return cloudpickle.load(f)


@pytest.fixture(scope="module")
def input_columns():
    assert SCHEMA_PATH.exists(), f"Input schema not found at {SCHEMA_PATH}"
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)["input_columns"]


def test_model_pipeline_structure(model):
    """Ensure the saved model is a Pipeline with features, preprocessor, and classifier stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "features" in step_names, "Pipeline missing 'features' stage"
    assert "preprocessor" in step_names, "Pipeline missing 'preprocessor' stage"
    assert "classifier" in step_names, "Pipeline missing 'classifier' stage"


def test_single_row_inference(model, input_columns):
    """Test inference on a single typical hotel booking."""
    sample = pd.DataFrame([_make_booking_row()])[input_columns]
    pred = model.predict(sample)
    assert len(pred) == 1
    assert int(pred[0]) in VALID_CLASSES


def test_batch_inference_and_probabilities(model, input_columns):
    """Test batch inference and verify probability distributions sum to ~1.0."""
    rows = [
        _make_booking_row(hotel="Resort Hotel", deposit_type="No Deposit", total_of_special_requests=2),
        _make_booking_row(lead_time=250, deposit_type="Non Refund", previous_cancellations=2, total_of_special_requests=0),
        _make_booking_row(market_segment="Direct", is_repeated_guest=1, required_car_parking_spaces=1, agent=np.nan),
    ]
    batch = pd.DataFrame(rows)[input_columns]

    preds = model.predict(batch)
    assert len(preds) == 3
    for p in preds:
        assert int(p) in VALID_CLASSES

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch)
        assert probas.shape == (3, 2)
        for row in probas:
            assert np.isclose(np.sum(row), 1.0, atol=1e-5)


def test_prediction_determinism(model, input_columns):
    """Ensure identical inputs yield identical outputs (deterministic)."""
    sample = pd.DataFrame([_make_booking_row()])[input_columns]
    pred_1 = model.predict(sample)[0]
    pred_2 = model.predict(sample)[0]
    assert pred_1 == pred_2
