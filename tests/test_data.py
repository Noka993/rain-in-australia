import pandas as pd
import pytest

from rain_in_australia import config, data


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


def test_add_row_id_is_first_column_and_monotone(frame):
    tagged = data.add_row_id(data.clean(frame))

    assert tagged.columns[0] == config.ID_COLUMN
    assert tagged[config.ID_COLUMN].tolist() == [0, 1]


def _labelled_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.date_range("2026-01-01", periods=40, freq="D"),
            "Location": ["Sydney"] * 20 + ["Perth"] * 20,
            "RainTomorrow": ["Yes"] * 10 + ["No"] * 30,
        }
    )


def test_train_val_split_is_stratified_and_disjoint():
    frame = _labelled_frame().assign(row_id=range(40))

    train, val = data.train_val_split(frame, val_size=0.3, random_state=config.RANDOM_STATE)

    assert (len(train), len(val)) == (28, 12)
    assert set(train["Location"]) | set(val["Location"]) == {"Sydney", "Perth"}
    assert not set(train["row_id"]) & set(val["row_id"])


def test_train_val_split_rejects_unlabelled_rows():
    with pytest.raises(ValueError, match="missing"):
        data.train_val_split(pd.DataFrame({"RainTomorrow": [None, None]}))


def test_train_val_split_rejects_missing_target_column():
    with pytest.raises(KeyError):
        data.train_val_split(pd.DataFrame({"Location": ["Sydney"]}))
