import numpy as np
import pandas as pd
import pytest

from rain_in_australia.features import GroupMedianImputer


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Location": ["A", "A", "A", "A", "B", "B"],
            "Month": [1, 1, 2, 2, 1, 1],
            "value": [10.0, 20.0, 5.0, np.nan, np.nan, np.nan],
            "RainToday": ["Yes", "No", None, "No", "Yes", None],
        }
    )


def _imputer() -> GroupMedianImputer:
    return GroupMedianImputer(min_group=2)


def test_group_median_is_used_for_large_enough_groups(frame):
    filled = _imputer().fit(frame).transform(frame)

    assert filled.loc[3, "value"] == pytest.approx(5.0)


def test_station_without_measurements_falls_back_to_month(frame):
    filled = _imputer().fit(frame).transform(frame)

    assert filled.loc[4, "value"] == pytest.approx(15.0)
    assert filled.loc[5, "value"] == pytest.approx(15.0)


def test_transform_uses_training_statistics_only(frame):
    fitted = _imputer().fit(frame)

    shifted = pd.DataFrame(
        {"Location": ["A", "A"], "Month": [1, 1], "value": [1000.0, np.nan]}
    )
    filled = fitted.transform(shifted)

    assert filled.loc[1, "value"] == pytest.approx(15.0)


def test_unseen_location_does_not_raise(frame):
    fitted = _imputer().fit(frame)
    unseen = pd.DataFrame({"Location": ["C"], "Month": [1], "value": [np.nan]})

    filled = fitted.transform(unseen)

    assert filled.loc[0, "value"] == pytest.approx(15.0)


def test_categorical_columns_and_keys_are_untouched(frame):
    filled = _imputer().fit(frame).transform(frame)

    assert filled["Location"].tolist() == frame["Location"].tolist()
    assert filled["Month"].tolist() == frame["Month"].tolist()
    assert filled["RainToday"].isna().sum() == 2


def test_values_missing_from_both_group_and_month_use_global_median():
    frame = pd.DataFrame({"Location": ["A", "A"], "Month": [1, 1], "value": [4.0, np.nan]})

    filled = GroupMedianImputer(group_keys=("Location", "Month"), min_group=5).fit(
        frame
    ).transform(frame)

    assert filled.loc[1, "value"] == pytest.approx(4.0)


def test_imputer_does_not_require_group_columns():
    frame = pd.DataFrame({"value": [1.0, np.nan, 3.0]})

    filled = _imputer().fit(frame).transform(frame)

    assert filled.loc[1, "value"] == pytest.approx(2.0)


def test_imputer_can_be_limited_to_the_global_median(frame):
    imputer = GroupMedianImputer(group_keys=())

    filled = imputer.fit(frame).transform(frame)

    assert filled.loc[3, "value"] == pytest.approx(10.0)
    assert filled.loc[4, "value"] == pytest.approx(10.0)
