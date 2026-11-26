"""Hotel booking cancellation pipeline.

Run every stage from the project root, for example:
    python -m src.data_ingestion
or run them all in order with:
    dvc repro
"""
import logging
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)


def load_params(section: str) -> dict:
    """Read one section of params.yaml (e.g. 'model_building')."""
    with open(PROJECT_ROOT / "params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)[section]


def mlflow_tracking_uri(params: dict) -> str:
    """SQLite tracking URI that always points at the project root."""
    return f"sqlite:///{(PROJECT_ROOT / params['tracking_db']).as_posix()}"
