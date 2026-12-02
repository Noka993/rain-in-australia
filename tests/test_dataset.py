import json

import joblib
import numpy as np
import pandas as pd
import pytest

from rain_in_australia import config, dataset


@pytest.fixture
def raw_csv(tmp_path):
    rng = np.random.default_rng(0)
    rows = 60
    frame = pd.DataFrame(
        {
            "Date": pd.date_range("2010-01-01", periods=rows, freq="D"),
            "Location": rng.choice(["Sydney", "Perth", "Darwin"], rows),
            "MinTemp": rng.normal(12, 4, rows).round(1),
            "MaxTemp": rng.normal(24, 5, rows).round(1),
            "Rainfall": np.where(rng.random(rows) < 0.3, rng.random(rows) * 10, 0).round(1),
            "Humidity3pm": rng.integers(30, 90, rows).astype(float),
            "Evaporation": np.where(rng.random(rows) < 0.4, np.nan, 5.0),
            "Sunshine": np.where(rng.random(rows) < 0.5, np.nan, 6.0),
            "Cloud3pm": np.where(rng.random(rows) < 0.3, np.nan, 4.0),
            "Cloud9am": np.where(rng.random(rows) < 0.3, np.nan, 4.0),
            "RainTomorrow": rng.choice(["Yes", "No"], rows, p=[0.25, 0.75]),
        }
    )
    frame.loc[0, "RainTomorrow"] = None
    path = tmp_path / "weatherAUS.csv"
    frame.to_csv(path, index=False)
    return path


def test_build_writes_split_and_handoff_artifacts(raw_csv, tmp_path):
    dataset.build(
        raw_csv,
        processed_dir=tmp_path / "processed",
        model_dir=tmp_path / "models",
        report_dir=tmp_path / "reports",
    )

    train = pd.read_csv(tmp_path / "processed" / "train.csv")
    val = pd.read_csv(tmp_path / "processed" / "val.csv")

    assert len(train) + len(val) == 59
    assert len(val) == pytest.approx(round(59 * config.VAL_SIZE))
    assert list(train.columns) == list(val.columns)
    assert train.columns[0] == config.ID_COLUMN
    assert "RainTomorrow" in train.columns
    assert not set(train[config.ID_COLUMN]) & set(val[config.ID_COLUMN])


def test_build_persists_a_preprocessor_fitted_on_train_only(raw_csv, tmp_path):
    dataset.build(
        raw_csv,
        processed_dir=tmp_path / "processed",
        model_dir=tmp_path / "models",
        report_dir=tmp_path / "reports",
    )

    preprocessor = joblib.load(tmp_path / "models" / "preprocessor.joblib")
    val = pd.read_csv(tmp_path / "processed" / "val.csv")
    names = json.loads((tmp_path / "models" / "feature_names.json").read_text())

    transformed = preprocessor.transform(val.drop(columns=[config.TARGET]))

    assert transformed.shape == (len(val), len(names["output"]))
    assert np.isfinite(transformed).all()
    assert config.DATE_COLUMN in names["excluded"]
    assert config.ID_COLUMN in names["excluded"]


def test_build_records_dataset_summary(raw_csv, tmp_path):
    dataset.build(
        raw_csv,
        processed_dir=tmp_path / "processed",
        model_dir=tmp_path / "models",
        report_dir=tmp_path / "reports",
    )

    summary = json.loads((tmp_path / "reports" / "dataset.json").read_text())

    assert summary["rows_total"] == 59
    assert summary["rows_train"] + summary["rows_val"] == 59
    assert 0 < summary["positive_rate"] < 1
    assert summary["features_transformed"] > 0
    assert "scikit-learn" in summary["environment"]
