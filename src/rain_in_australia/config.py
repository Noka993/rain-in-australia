"""Project paths and modelling constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

RAW_FILE = RAW_DIR / "weatherAUS.csv"
MODEL_FILE = MODEL_DIR / "model.joblib"

TARGET = "RainTomorrow"
POSITIVE_LABEL = "Yes"
DATE_COLUMN = "Date"
RANDOM_STATE = 42
TEST_SIZE = 0.2
