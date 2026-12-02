"""Loading, cleaning and splitting the Rain in Australia dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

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


def split_xy(
    df: pd.DataFrame, *, target: str = config.TARGET
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features from the binary target."""
    y = (df[target] == config.POSITIVE_LABEL).astype(int)
    X = df.drop(columns=[target])
    return X, y
