import numpy as np
import pandas as pd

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


def test_feature_columns_separates_numeric_and_categorical():
    numeric, categorical = features.feature_columns(_frame())

    assert numeric == ["Rainfall", "Humidity3pm"]
    assert categorical == ["Location"]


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
