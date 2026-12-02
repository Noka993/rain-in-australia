import numpy as np
import pandas as pd
import pytest

from rain_in_australia import config, train


@pytest.fixture
def split() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    rows = 120
    frame = pd.DataFrame(
        {
            "Location": rng.choice(["Sydney", "Perth"], rows),
            "MinTemp": rng.normal(12, 3, rows),
            "MaxTemp": rng.normal(24, 4, rows),
            "Rainfall": np.where(rng.random(rows) < 0.3, 2.0, 0.0),
            "Humidity3pm": rng.integers(30, 90, rows).astype(float),
            "RainTomorrow": rng.choice(["Yes", "No"], rows, p=[0.25, 0.75]),
        }
    )
    noisy = frame["Humidity3pm"] + rng.normal(0, 8, rows)
    frame["RainTomorrow"] = np.where(noisy > 62, "Yes", "No")
    return frame.drop(columns=[config.TARGET]), (
        frame[config.TARGET] == config.POSITIVE_LABEL
    ).astype(int)


def test_build_pipeline_keeps_preprocessing_inside(split):
    X, _ = split

    pipeline = train.build_pipeline("decision-tree", X)

    assert list(pipeline.named_steps) == ["preprocess", "model"]


def test_evaluate_returns_ranking_metrics_above_chance(split):
    X, y = split
    pipeline = train.build_pipeline("logistic-regression", X).fit(X, y)

    metrics = train.evaluate(pipeline, X, y)

    assert set(metrics) >= {"accuracy", "roc_auc", "average_precision", "f1", "confusion_matrix"}
    assert 0.5 <= metrics["roc_auc"] <= 1.0
    assert np.sum(metrics["confusion_matrix"]) == len(y)


def test_tuning_only_touches_the_training_split(split):
    X, y = split
    pipeline = train.build_pipeline("logistic-regression", X)

    search = train.tune(pipeline, "logistic-regression", X, y)

    assert search.best_params_["model__C"] in train.GRIDS["logistic-regression"]["model__C"]
    assert search.best_score_ >= 0.5
