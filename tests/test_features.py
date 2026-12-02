import numpy as np
import pandas as pd
import pytest

from rain_in_australia import features


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
            "Location": ["Sydney", "Perth", "Sydney"],
            "Rainfall": [0.0, None, 4.2],
            "Humidity3pm": [55.0, 61.0, None],
        }
    )


def _weather_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2010-01-15", "2010-07-15"]),
            "Location": ["Sydney", "Perth"],
            "MinTemp": [10.0, 5.0],
            "MaxTemp": [25.0, 15.0],
            "Temp9am": [18.0, 8.0],
            "Temp3pm": [24.0, 14.0],
            "Pressure9am": [1010.0, 1020.0],
            "Pressure3pm": [1002.0, 1012.0],
            "Humidity9am": [60.0, 80.0],
            "Humidity3pm": [45.0, 70.0],
            "WindSpeed9am": [10.0, 20.0],
            "WindSpeed3pm": [25.0, 15.0],
            "Evaporation": [None, 4.0],
            "Sunshine": [None, None],
            "Cloud9am": [3.0, None],
            "Cloud3pm": [None, None],
        }
    )


def test_feature_columns_separates_numeric_and_categorical():
    numeric, categorical = features.feature_columns(_frame())

    assert numeric == ["Rainfall", "Humidity3pm"]
    assert categorical == ["Location"]


def test_feature_columns_excludes_identifiers():
    frame = _frame().assign(row_id=[0, 1, 2])

    numeric, categorical = features.feature_columns(frame)

    assert "Date" not in numeric + categorical
    assert "row_id" not in numeric + categorical


def test_preprocessor_imputes_and_encodes():
    X = _frame()
    transformed = features.build_preprocessor(X).fit_transform(X)

    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()


def test_preprocessor_tolerates_unseen_category():
    X = _frame()
    preprocessor = features.build_preprocessor(X).fit(X)

    unseen = X.assign(Location=["Darwin", "Sydney", "Perth"])
    transformed = preprocessor.transform(unseen)

    assert transformed.shape[0] == len(unseen)


def test_engineered_differences_are_computed():
    engineered = features.add_engineered_features(_weather_frame())

    assert engineered.loc[0, "TempRange"] == pytest.approx(15.0)
    assert engineered.loc[0, "PressureChange"] == pytest.approx(-8.0)
    assert engineered.loc[0, "HumidityChange"] == pytest.approx(-15.0)
    assert engineered.loc[0, "TempChange3pm9am"] == pytest.approx(6.0)
    assert engineered.loc[0, "WindSpeedDiff"] == pytest.approx(15.0)


def test_month_and_season_come_from_date():
    engineered = features.add_engineered_features(_weather_frame())

    assert engineered["Month"].tolist() == [1, 7]
    assert engineered["Season"].tolist() == ["Summer", "Winter"]


def test_missing_heavy_counts_absent_measurements():
    engineered = features.add_engineered_features(_weather_frame())

    assert engineered["MissingHeavy"].tolist() == [3, 3]


def test_engineered_features_are_idempotent():
    once = features.add_engineered_features(_weather_frame())
    twice = features.add_engineered_features(once)

    assert list(once.columns) == list(twice.columns)
    assert twice.shape == once.shape


def test_difference_is_nan_when_either_input_is_missing():
    frame = pd.DataFrame(
        {"MaxTemp": [20.0], "MinTemp": [None], "Date": pd.to_datetime(["2010-01-01"])}
    )

    engineered = features.add_engineered_features(frame)

    assert np.isnan(engineered.loc[0, "TempRange"])


def test_preprocessor_output_is_finite_for_signed_differences():
    X = _weather_frame().drop(columns=["Date"])
    engineered = features.add_engineered_features(X)

    transformed = features.build_preprocessor(engineered).fit_transform(engineered)

    assert np.isfinite(transformed).all()
