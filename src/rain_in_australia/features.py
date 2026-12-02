"""Feature engineering and the leakage-safe preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config

DIFF_FEATURES = {
    "TempRange": ("MaxTemp", "MinTemp"),
    "PressureChange": ("Pressure3pm", "Pressure9am"),
    "HumidityChange": ("Humidity3pm", "Humidity9am"),
    "TempChange3pm9am": ("Temp3pm", "Temp9am"),
    "WindSpeedDiff": ("WindSpeed3pm", "WindSpeed9am"),
}

ENGINEERED_COLUMNS = (*DIFF_FEATURES, "Month", "Season", "MissingHeavy")


def _passthrough_feature_names(transformer, input_features):
    """Keep input feature names unchanged (used by FunctionTransformer)."""
    return np.asarray(input_features, dtype=object)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived weather features. Row-wise only, so it is split-safe.

    Idempotent: an already engineered frame (e.g. ``data/processed/train.csv``)
    is returned unchanged, so the same pipeline serves raw and processed frames.
    """
    if all(column in df.columns for column in DIFF_FEATURES):
        return df

    engineered = df.copy()

    for name, (later, earlier) in DIFF_FEATURES.items():
        if later in engineered.columns and earlier in engineered.columns:
            engineered[name] = (engineered[later] - engineered[earlier]).astype("float32")

    if config.DATE_COLUMN in engineered.columns and "Month" not in engineered.columns:
        month = pd.to_datetime(engineered[config.DATE_COLUMN]).dt.month
        engineered["Month"] = month.astype("int8")
        engineered["Season"] = month.map(config.SEASONS_BY_MONTH).astype("object")

    if all(column in engineered.columns for column in config.FOUR_HEAVY):
        if "MissingHeavy" not in engineered.columns:
            missing = engineered[list(config.FOUR_HEAVY)].isna().sum(axis=1)
            engineered["MissingHeavy"] = missing.astype("int8")

    return engineered


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Pipeline step that applies the derived features and tracks their names."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FeatureEngineer":
        self.input_columns_ = list(X.columns)
        self.output_columns_ = list(add_engineered_features(X).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_engineered_features(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.output_columns_, dtype=object)


def feature_columns(
    X: pd.DataFrame,
    *,
    drop: tuple[str, ...] = (config.DATE_COLUMN, config.ID_COLUMN),
) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) feature names, ignoring identifiers and dates."""
    usable = X.drop(columns=[c for c in drop if c in X.columns])
    numeric = usable.select_dtypes(include="number").columns.tolist()
    categorical = usable.select_dtypes(exclude="number").columns.tolist()
    return numeric, categorical


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Fill numeric gaps with medians of progressively broader training groups.

    Specificity order: ``Location x Month`` (only groups with at least
    ``min_group`` training rows) -> ``Location`` -> ``Month`` -> global median.
    The fallbacks are required because 19 stations never report Sunshine, so a
    station-month table alone leaves whole stations unfilled.
    """

    def __init__(
        self,
        group_keys: tuple[str, ...] = config.GROUP_KEYS,
        min_group: int = config.MIN_GROUP_SIZE,
    ) -> None:
        self.group_keys = group_keys
        self.min_group = min_group

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "GroupMedianImputer":
        numeric = [
            column
            for column in X.select_dtypes(include="number").columns
            if column not in self.group_keys
        ]
        self.columns_ = numeric
        self.n_features_in_ = X.shape[1]
        self.global_ = {column: X[column].median() for column in numeric}
        self.tables_: dict[tuple[str, ...], pd.DataFrame] = {}

        if numeric and self.group_keys and all(key in X.columns for key in self.group_keys):
            keys = tuple(self.group_keys)
            grouped = X.groupby(list(keys))[numeric].median()
            sizes = X.groupby(list(keys)).size()
            self.tables_[keys] = grouped.loc[sizes >= self.min_group]

        for key in self.group_keys:
            if numeric and key in X.columns:
                self.tables_[(key,)] = X.groupby(key)[numeric].median()

        return self

    def _lookup(self, X: pd.DataFrame, keys: tuple[str, ...]) -> np.ndarray:
        table = self.tables_[keys]
        merged = X[list(keys)].merge(
            table,
            left_on=list(keys),
            right_index=True,
            how="left",
            sort=False,
        )
        return merged[self.columns_].to_numpy(dtype="float64")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        columns = [column for column in self.columns_ if column in out.columns]
        if not columns:
            return out

        filled = out[columns].astype("float64")
        for keys in self.tables_:
            if not all(key in out.columns for key in keys):
                continue
            filled = filled.where(filled.notna(), self._lookup(out, keys))

        for column in columns:
            filled[column] = filled[column].fillna(self.global_.get(column, np.nan))

        out[columns] = filled
        return out

    def get_feature_names_out(self, input_features=None):
        return _passthrough_feature_names(self, input_features)


def build_preprocessor(X: pd.DataFrame) -> Pipeline:
    """Engineering -> group imputation -> scaling/encoding, fitted on train only."""
    engineered = add_engineered_features(X)
    numeric, categorical = feature_columns(engineered)

    skewed = [column for column in numeric if column in config.SKEWED_COLUMNS]
    plain = [column for column in numeric if column not in config.SKEWED_COLUMNS]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if plain:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                plain,
            )
        )
    if skewed:
        transformers.append(
            (
                "skewed",
                Pipeline(
                    steps=[
                        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                skewed,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )

    encoder = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("engineer", FeatureEngineer()),
            ("group_impute", GroupMedianImputer()),
            ("encode", encoder),
        ]
    )
