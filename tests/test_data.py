import pandas as pd
import pytest

from rain_in_australia import data


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-03"]),
            "Location": ["Sydney", "Sydney", "Perth", "Perth"],
            "MinTemp": [11.0, 12.5, None, None],
            "RainTomorrow": ["No", None, "Yes", "Yes"],
        }
    )


def test_clean_drops_missing_labels(frame):
    cleaned = data.clean(frame)

    assert len(cleaned) == 2
    assert cleaned["RainTomorrow"].notna().all()


def test_clean_removes_duplicate_rows(frame):
    cleaned = data.clean(frame)

    assert not cleaned.duplicated().any()


def test_clean_rejects_frame_without_target(frame):
    with pytest.raises(KeyError):
        data.clean(frame.drop(columns=["RainTomorrow"]))


def test_split_xy_encodes_positive_label(frame):
    X, y = data.split_xy(data.clean(frame))

    assert "RainTomorrow" not in X.columns
    assert y.tolist() == [0, 1]
    assert y.dtype.kind in "iu"
