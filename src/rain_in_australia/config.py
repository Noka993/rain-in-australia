"""Project paths and modelling constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORT_DIR / "figures"

RAW_FILE = RAW_DIR / "weatherAUS.csv"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
VAL_FILE = PROCESSED_DIR / "val.csv"
PREPROCESSOR_FILE = MODEL_DIR / "preprocessor.joblib"
FEATURE_NAMES_FILE = MODEL_DIR / "feature_names.json"

TARGET = "RainTomorrow"
POSITIVE_LABEL = "Yes"
DATE_COLUMN = "Date"
ID_COLUMN = "row_id"
RANDOM_STATE = 42
VAL_SIZE = 0.3

FOUR_HEAVY = ("Evaporation", "Sunshine", "Cloud9am", "Cloud3pm")
SKEWED_COLUMNS = ("Rainfall", "Evaporation", "Sunshine", "WindGustSpeed")
GROUP_KEYS = ("Location", "Month")
MIN_GROUP_SIZE = 30

SEASONS_BY_MONTH = {
    12: "Summer",
    1: "Summer",
    2: "Summer",
    3: "Autumn",
    4: "Autumn",
    5: "Autumn",
    6: "Winter",
    7: "Winter",
    8: "Winter",
    9: "Spring",
    10: "Spring",
    11: "Spring",
}
