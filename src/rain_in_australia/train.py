"""Train and evaluate the next-day rain classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from . import config, data, features

MODELS = {
    "logistic-regression": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
    "gradient-boosting": lambda: HistGradientBoostingClassifier(random_state=config.RANDOM_STATE),
}


def build_pipeline(model_name: str, X) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", features.build_preprocessor(X)),
            ("model", MODELS[model_name]()),
        ]
    )


def train(
    model_name: str = "gradient-boosting", *, raw_path: str | Path | None = None
) -> dict[str, float]:
    df = data.clean(data.load_raw(raw_path))
    X, y = data.split_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    pipeline = build_pipeline(model_name, X_train)
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    predicted = pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }
    print(f"model={model_name}")
    print(f"rows={len(df)} features={X.shape[1]}")
    for name, value in metrics.items():
        print(f"{name}={value:.4f}")
    print(classification_report(y_test, predicted, target_names=["no rain", "rain"]))

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODEL_FILE)
    print(f"saved model to {config.MODEL_FILE}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=sorted(MODELS),
        default="gradient-boosting",
        help="estimator to fit (default: gradient-boosting)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="path to weatherAUS.csv (default: data/raw/weatherAUS.csv)",
    )
    args = parser.parse_args()
    train(args.model, raw_path=args.data)


if __name__ == "__main__":
    main()
