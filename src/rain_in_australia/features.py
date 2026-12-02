"""Preprocessing pipeline for the weather features."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def feature_columns(X: pd.DataFrame, *, drop: tuple[str, ...] = (config.DATE_COLUMN,)) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) column names, ignoring identifiers and dates."""
    usable = X.drop(columns=[c for c in drop if c in X.columns])
    numeric = usable.select_dtypes(include="number").columns.tolist()
    categorical = usable.select_dtypes(exclude="number").columns.tolist()
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Impute, scale numeric features and one-hot encode categorical ones."""
    numeric, categorical = feature_columns(X)

    numeric_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
