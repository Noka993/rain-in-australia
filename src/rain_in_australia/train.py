"""Tune and evaluate the classification models on the prepared splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config, data, dataset, features

MODELS = {
    "knn": lambda: KNeighborsClassifier(
        n_neighbors=49, weights="distance", algorithm="brute", n_jobs=-1
    ),
    "decision-tree": lambda: DecisionTreeClassifier(
        max_depth=10,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
    ),
    "logistic-regression": lambda: LogisticRegression(
        max_iter=2000, class_weight="balanced"
    ),
    "gradient-boosting": lambda: HistGradientBoostingClassifier(
        random_state=config.RANDOM_STATE
    ),
}

# Ranges tuned on the 70% training split only.
GRIDS = {
    "knn": {
        "model__n_neighbors": [15, 31, 49, 75, 101],
        "model__weights": ["distance"],
        "model__p": [1, 2],
    },
    "decision-tree": {
        "model__max_depth": [3, 5, 7, 10, 15],
        "model__min_samples_leaf": [20, 100],
    },
    "logistic-regression": {"model__C": [0.1, 1.0, 10.0]},
    "gradient-boosting": {
        "model__max_depth": [3, None],
        "model__learning_rate": [0.05, 0.1],
    },
}

SCORING = {"auc": "roc_auc", "ap": "average_precision", "f1": "f1"}


def build_pipeline(model_name: str, X: pd.DataFrame) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", features.build_preprocessor(X)),
            ("model", MODELS[model_name]()),
        ]
    )


def tune(pipeline: Pipeline, model_name: str, X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """Grid search with shared folds; every statistic comes from the training split."""
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=GRIDS[model_name],
        scoring=SCORING,
        refit="auc",
        cv=StratifiedKFold(
            n_splits=3, shuffle=True, random_state=config.RANDOM_STATE
        ),
        n_jobs=1,
        return_train_score=False,
    )
    search.fit(X, y)
    return search


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    probabilities = pipeline.predict_proba(X)[:, 1]
    predicted = pipeline.predict(X)

    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "f1": float(f1_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted)),
        "confusion_matrix": confusion_matrix(y, predicted).tolist(),
        "positive_rate": float(y.mean()),
    }


def _load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not config.TRAIN_FILE.exists() or not config.VAL_FILE.exists():
        print("processed splits missing, running the dataset build first")
        dataset.build()
    return pd.read_csv(config.TRAIN_FILE), pd.read_csv(config.VAL_FILE)


def _search_frame(search: GridSearchCV) -> pd.DataFrame:
    results = pd.DataFrame(search.cv_results_)
    keep = [
        column
        for column in results.columns
        if column.startswith("param_")
        or column in {"mean_test_auc", "std_test_auc", "mean_test_ap", "mean_test_f1", "rank_test_auc"}
    ]
    return results[keep].sort_values("rank_test_auc")


def _plot_tuning(search: GridSearchCV, model_name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(search.cv_results_)

    if model_name == "knn":
        parameter, xlabel = "param_model__n_neighbors", "k (neighbours)"
        name = "fig_knn_k_curve.png"
    elif model_name == "decision-tree":
        parameter, xlabel = "param_model__max_depth", "max depth"
        name = "fig_tree_depth_curve.png"
    else:
        return

    curve = results.groupby(parameter)["mean_test_auc"].max()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve.index.astype(str), curve.values, marker="o")
    ax.set_title(f"{model_name} - CV ROC AUC")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mean CV ROC AUC")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=150)
    plt.close(fig)


def _plot_results(
    pipeline: Pipeline, X_val: pd.DataFrame, y_val: pd.Series, model_name: str
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    probabilities = pipeline.predict_proba(X_val)[:, 1]
    predicted = pipeline.predict(X_val)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for labels, values, label in (
        ("roc", roc_curve(y_val, probabilities), "ROC"),
        ("pr", precision_recall_curve(y_val, probabilities), "PR"),
    ):
        if labels == "roc":
            fpr, tpr, _ = values
            ax.plot(fpr, tpr, label=f"ROC (AUC {roc_auc_score(y_val, probabilities):.3f})")
        else:
            precision, recall, _ = values
            ax.plot(recall, precision,
                    label=f"PR (AP {average_precision_score(y_val, probabilities):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1)
    ax.set_title(f"{model_name} - validation curves")
    ax.set_xlabel("false positive rate / recall")
    ax.set_ylabel("true positive rate / precision")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"fig_roc_pr_{model_name}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_val, predicted, display_labels=["no rain", "rain"], ax=ax, colorbar=False
    )
    ax.set_title(f"{model_name} - validation confusion matrix")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"fig_confusion_{model_name}.png", dpi=150)
    plt.close(fig)


def run(
    model_name: str = "knn",
    *,
    tune_model: bool = False,
    plots: bool = False,
    raw_path: Path | str | None = None,
) -> dict:
    started = time.perf_counter()
    if raw_path is not None or not config.TRAIN_FILE.exists():
        train, val = dataset.build(raw_path)
    else:
        train, val = _load_splits()

    X_train, y_train = data.split_xy(train)
    X_val, y_val = data.split_xy(val)

    pipeline = build_pipeline(model_name, X_train)
    search = None
    if tune_model and model_name in GRIDS:
        search = tune(pipeline, model_name, X_train, y_train)
        pipeline = search.best_estimator_
        params = {k: v for k, v in search.best_params_.items()}
        print(f"best params: {params}")
        print(f"best CV AUC: {search.best_score_:.4f}")
    else:
        pipeline.fit(X_train, y_train)
        params = pipeline.named_steps["model"].get_params()

    metrics = evaluate(pipeline, X_val, y_val)
    runtime = time.perf_counter() - started

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    model_file = config.MODEL_DIR / f"{model_name}.joblib"
    joblib.dump(pipeline, model_file)

    report = {
        "model": model_name,
        "params": {k: (None if v is None else v) for k, v in params.items()},
        "tuned": bool(search is not None),
        "cv_best_auc": float(search.best_score_) if search is not None else None,
        "rows_train": int(len(train)),
        "rows_val": int(len(val)),
        "features": int(len(pipeline.named_steps["preprocess"].get_feature_names_out())),
        "runtime_s": round(runtime, 1),
        "validation": metrics,
    }
    (config.REPORT_DIR / f"metrics_{model_name}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    if search is not None:
        _search_frame(search).to_json(
            config.REPORT_DIR / f"cv_{model_name}.json", orient="records", indent=2
        )
        if plots:
            _plot_tuning(search, model_name)
    if plots:
        _plot_results(pipeline, X_val, y_val, model_name)

    print(
        f"{model_name}: auc={metrics['roc_auc']:.4f} ap={metrics['average_precision']:.4f} "
        f"acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} ({runtime:.0f}s)"
    )
    print(classification_report(y_val, pipeline.predict(X_val),
                                target_names=["no rain", "rain"]))
    print(f"saved {model_file.name} and reports/metrics_{model_name}.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=sorted(MODELS),
        default="knn",
        help="estimator to fit (default: knn)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="grid search on the training split before evaluating",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="write tuning, ROC/PR and confusion figures to reports/figures",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="rebuild the splits from this raw CSV instead of data/raw/weatherAUS.csv",
    )
    args = parser.parse_args()
    run(args.model, tune_model=args.tune, plots=args.plots, raw_path=args.data)


if __name__ == "__main__":
    main()
