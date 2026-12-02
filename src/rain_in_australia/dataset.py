"""Materialise the processed splits and the shared preprocessor for Person 2."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import config, data, features

_VERSION_KEYS = ("python", "pandas", "numpy", "scikit-learn")


def _environment() -> dict[str, str]:
    import sys

    return {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
    }


def build(
    raw_path: Path | str | None = None,
    *,
    processed_dir: Path | None = None,
    model_dir: Path | None = None,
    report_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean, engineer, split 70/30, then persist CSVs and the fitted pipeline."""
    processed = Path(processed_dir or config.PROCESSED_DIR)
    models = Path(model_dir or config.MODEL_DIR)
    reports = Path(report_dir or config.REPORT_DIR)
    for directory in (processed, models, reports):
        directory.mkdir(parents=True, exist_ok=True)

    frame = features.add_engineered_features(
        data.add_row_id(data.clean(data.load_raw(raw_path)))
    )
    train, val = data.train_val_split(frame)

    train.to_csv(processed / "train.csv", index=False)
    val.to_csv(processed / "val.csv", index=False)

    X_train, _ = data.split_xy(train)
    preprocessor = features.build_preprocessor(X_train)
    transformed = preprocessor.fit_transform(X_train)

    joblib.dump(preprocessor, models / "preprocessor.joblib")

    names = {
        "input": list(X_train.columns),
        "output": list(preprocessor.get_feature_names_out()),
        "excluded": [config.DATE_COLUMN, config.ID_COLUMN],
    }
    (models / "feature_names.json").write_text(json.dumps(names, indent=2) + "\n")

    summary = {
        "rows_total": int(len(frame)),
        "rows_train": int(len(train)),
        "rows_val": int(len(val)),
        "positive_rate": float((frame[config.TARGET] == config.POSITIVE_LABEL).mean()),
        "features_input": len(names["input"]),
        "features_transformed": int(transformed.shape[1]),
        "environment": _environment(),
    }
    (reports / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"train={len(train)} val={len(val)} "
        f"features={summary['features_input']}->{summary['features_transformed']}"
    )
    return train, val


def main() -> None:
    build()


if __name__ == "__main__":
    main()
