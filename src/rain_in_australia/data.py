"""Loading, cleaning and splitting the Rain in Australia dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    """Read the raw CSV, parsing the observation date."""
    source = Path(path) if path is not None else config.RAW_FILE
    if not source.exists():
        raise FileNotFoundError(
            f"Dataset not found at {source}. "
            "Download weatherAUS.csv from Kaggle into data/raw/."
        )
    return pd.read_csv(source, parse_dates=[config.DATE_COLUMN])


def clean(df: pd.DataFrame, *, target: str = config.TARGET) -> pd.DataFrame:
    """Drop rows without a label and duplicate observations."""
    if target not in df.columns:
        raise KeyError(f"Target column {target!r} is missing from the dataset")
    cleaned = df.dropna(subset=[target]).drop_duplicates().reset_index(drop=True)
    return cleaned


def add_row_id(df: pd.DataFrame, *, column: str = config.ID_COLUMN) -> pd.DataFrame:
    """Attach a stable row identifier (call it after cleaning)."""
    with_id = df.copy()
    with_id.insert(0, column, range(len(with_id)))
    return with_id


def split_xy(
    df: pd.DataFrame, *, target: str = config.TARGET
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features from the binary target."""
    y = (df[target] == config.POSITIVE_LABEL).astype(int)
    X = df.drop(columns=[target])
    return X, y


def train_val_split(
    df: pd.DataFrame,
    *,
    val_size: float = config.VAL_SIZE,
    random_state: int = config.RANDOM_STATE,
    target: str = config.TARGET,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation split; the validation set is never fitted on."""
    if df[target].isna().any():
        raise ValueError("target contains missing values; call clean() first")
    train, val = train_test_split(
        df,
        test_size=val_size,
        random_state=random_state,
        stratify=df[target],
    )
    return train.reset_index(drop=True), val.reset_index(drop=True)
