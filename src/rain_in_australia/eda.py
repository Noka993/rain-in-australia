"""Exploratory analysis: the tables and figures used in the report slides."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, data, features


def _save(fig: plt.Figure, name: str) -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_class_balance(df: pd.DataFrame) -> Path:
    counts = df[config.TARGET].value_counts()
    positive_rate = counts.get(config.POSITIVE_LABEL, 0) / counts.sum()

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, color=["#4c78a8", "#f58518"])
    ax.axhline(counts.max(), color="#999999", linestyle="--", linewidth=1)
    ax.set_title(f"Class balance - positive rate {positive_rate:.1%}")
    ax.set_ylabel("observations")
    for bar, value in zip(bars, counts.values):
        ax.annotate(f"{value:,}", (bar.get_x() + bar.get_width() / 2, value),
                    ha="center", va="bottom", fontsize=9)
    ax.text(0.99, 0.95, f"always-'No' accuracy: {1 - positive_rate:.1%}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#666666")
    return _save(fig, "fig_class_balance.png")


def plot_missingness(df: pd.DataFrame) -> Path:
    missing = df.isna().mean().mul(100).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(7, 8))
    colors = ["#d62728" if column in config.FOUR_HEAVY else "#4c78a8" for column in missing.index]
    ax.barh(missing.index[::-1], missing.values[::-1], color=colors[::-1])
    ax.set_title("Missing values per column (%)")
    ax.set_xlabel("% missing")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, "fig_missingness.png")


def plot_missingness_by_station(df: pd.DataFrame) -> Path:
    table = (
        df.groupby("Location")[list(config.FOUR_HEAVY)]
        .apply(lambda block: block.isna().mean() * 100)
    )
    table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(6.5, 10))
    image = ax.imshow(table.to_numpy(), aspect="auto", cmap="Reds", vmin=0, vmax=100)
    ax.set_xticks(range(len(config.FOUR_HEAVY)), config.FOUR_HEAVY, rotation=30, ha="right")
    ax.set_yticks(range(len(table)), table.index, fontsize=7)
    ax.set_title("Missing % by station and heavy column")
    fig.colorbar(image, ax=ax, label="% missing", fraction=0.046)
    return _save(fig, "fig_missingness_heatmap.png")


def plot_missing_pattern(df: pd.DataFrame) -> Path:
    counts = df[list(config.FOUR_HEAVY)].isna().sum(axis=1).value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#4c78a8")
    ax.set_title("Rows by number of missing heavy columns")
    ax.set_xlabel("missing among Evaporation/Sunshine/Cloud9am/Cloud3pm")
    ax.set_ylabel("rows")
    for bar, value in zip(bars, counts.values):
        ax.annotate(f"{value:,}", (bar.get_x() + bar.get_width() / 2, value),
                    ha="center", va="bottom", fontsize=9)
    return _save(fig, "fig_missing_pattern.png")


def plot_target_by_month(df: pd.DataFrame) -> Path:
    rate = df.groupby("Month")[config.TARGET].apply(
        lambda labels: (labels == config.POSITIVE_LABEL).mean()
    ).mul(100)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rate.index, rate.values, marker="o", color="#4c78a8")
    ax.axhline((df[config.TARGET] == config.POSITIVE_LABEL).mean() * 100,
               color="#999999", linestyle="--", linewidth=1)
    ax.set_title("RainTomorrow rate by month")
    ax.set_xlabel("month")
    ax.set_ylabel("% rain tomorrow")
    ax.set_xticks(range(1, 13))
    ax.grid(alpha=0.3)
    return _save(fig, "fig_target_by_month.png")


def plot_target_by_location(df: pd.DataFrame) -> Path:
    rate = df.groupby("Location")[config.TARGET].apply(
        lambda labels: (labels == config.POSITIVE_LABEL).mean()
    ).mul(100).sort_values()

    fig, ax = plt.subplots(figsize=(7, 11))
    ax.barh(rate.index, rate.values, color="#4c78a8")
    ax.axvline((df[config.TARGET] == config.POSITIVE_LABEL).mean() * 100,
               color="#d62728", linestyle="--", linewidth=1)
    ax.set_title("RainTomorrow rate by location")
    ax.set_xlabel("% rain tomorrow")
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, "fig_target_by_location.png")


def plot_raintoday(df: pd.DataFrame) -> Path:
    rate = df.groupby(df["RainToday"].fillna("missing"))[config.TARGET].apply(
        lambda labels: (labels == config.POSITIVE_LABEL).mean()
    ).mul(100)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(rate.index, rate.values, color=["#4c78a8", "#f58518", "#999999"][: len(rate)])
    ax.set_title("RainTomorrow rate given RainToday")
    ax.set_ylabel("% rain tomorrow")
    for bar, value in zip(bars, rate.values):
        ax.annotate(f"{value:.1f}%", (bar.get_x() + bar.get_width() / 2, value),
                    ha="center", va="bottom", fontsize=9)
    return _save(fig, "fig_raintoday.png")


def plot_derived_distributions(df: pd.DataFrame) -> Path:
    columns = list(features.DIFF_FEATURES)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, column in zip(axes.ravel(), columns):
        for label, color in (("No", "#4c78a8"), ("Yes", "#f58518")):
            values = df.loc[df[config.TARGET] == label, column].dropna()
            ax.hist(values, bins=40, density=True, alpha=0.55, color=color, label=label)
        ax.set_title(column, fontsize=10)
        ax.tick_params(labelsize=8)
    axes.ravel()[-1].axis("off")
    axes.ravel()[0].legend(title=config.TARGET, fontsize=8)
    fig.suptitle("Derived features by class", y=0.99)
    return _save(fig, "fig_distributions_by_class.png")


def plot_correlation(df: pd.DataFrame) -> Path:
    numeric = [
        column for column in df.select_dtypes(include="number").columns
        if column not in {config.ID_COLUMN}
    ]
    correlation = df[numeric].corr(method="spearman")

    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(correlation.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    labels = correlation.columns
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        if label.get_text() in features.DIFF_FEATURES:
            label.set_fontweight("bold")
    ax.set_title("Spearman correlation (derived features in bold)")
    fig.colorbar(image, ax=ax, fraction=0.046)
    return _save(fig, "fig_correlation.png")


OUTLIER_COLUMNS = (
    "Rainfall",
    "Evaporation",
    "Sunshine",
    "WindGustSpeed",
    "WindSpeed3pm",
    "WindSpeed9am",
    "Pressure9am",
    "Humidity3pm",
)


def iqr_counts(series: pd.Series) -> dict[str, float]:
    """1.5 IQR fences and the number of observations outside them."""
    clean = series.dropna()
    q1, q3 = clean.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {
        "q1": float(q1),
        "q3": float(q3),
        "low": float(low),
        "high": float(high),
        "below": int((clean < low).sum()),
        "above": int((clean > high).sum()),
    }


def plot_outliers(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, column in zip(axes.ravel(), OUTLIER_COLUMNS):
        counts = iqr_counts(df[column])
        ax.boxplot(
            df[column].dropna(),
            vert=False,
            whis=1.5,
            widths=0.6,
            showfliers=False,
        )
        ax.set_title(
            f"{column}\n{counts['above']:,} above fence, {counts['below']:,} below",
            fontsize=9,
        )
        ax.set_yticks([])
    fig.suptitle("Spread and 1.5 IQR fences (whiskers; fliers summarised in titles)")
    return _save(fig, "fig_outliers.png")


def outlier_table(df: pd.DataFrame) -> str:
    columns = ["Rainfall", "Evaporation", "Sunshine", "WindGustSpeed"]
    rows = [
        "| column | p50 | p99 | max | IQR fence | below | above |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for column in columns:
        series = df[column].dropna()
        counts = iqr_counts(series)
        rows.append(
            f"| {column} | {series.median():.1f} | {series.quantile(0.99):.1f} | "
            f"{series.max():.1f} | {counts['low']:.1f} … {counts['high']:.1f} | "
            f"{counts['below']:,} | {counts['above']:,} |"
        )
    return "\n".join(rows)


def summary(df: pd.DataFrame) -> dict:
    positive = df[config.TARGET] == config.POSITIVE_LABEL
    by_month = df.groupby("Month")[config.TARGET].apply(lambda s: (s == config.POSITIVE_LABEL).mean())
    by_location = df.groupby("Location")[config.TARGET].apply(lambda s: (s == config.POSITIVE_LABEL).mean())
    sunshine_missing = df.groupby("Location")["Sunshine"].apply(lambda s: s.notna().sum())
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "locations": int(df["Location"].nunique()),
        "date_min": str(df[config.DATE_COLUMN].min().date()),
        "date_max": str(df[config.DATE_COLUMN].max().date()),
        "positive_rate": float(positive.mean()),
        "missing_pct": {c: round(float(v), 1) for c, v in df.isna().mean().mul(100).items()},
        "stations_without_sunshine": int((sunshine_missing == 0).sum()),
        "rows_missing_all_heavy": int(df[list(config.FOUR_HEAVY)].isna().all(axis=1).sum()),
        "raintoday_rate": {
            str(k): round(float(v), 3)
            for k, v in df.groupby(df["RainToday"].fillna("missing"))[config.TARGET]
            .apply(lambda s: (s == config.POSITIVE_LABEL).mean())
            .items()
        },
        "outliers": {column: iqr_counts(df[column]) for column in OUTLIER_COLUMNS},
        "target_by_month_pct": {int(k): round(float(v) * 100, 1) for k, v in by_month.items()},
        "target_by_location_pct": {
            "min": round(float(by_location.min()) * 100, 1),
            "max": round(float(by_location.max()) * 100, 1),
            "argmin": str(by_location.idxmin()),
            "argmax": str(by_location.idxmax()),
        },
    }


def run(raw_path: Path | str | None = None) -> dict:
    frame = features.add_engineered_features(
        data.add_row_id(data.clean(data.load_raw(raw_path)))
    )
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)

    figures = [
        plot_class_balance(frame),
        plot_missingness(frame),
        plot_missingness_by_station(frame),
        plot_missing_pattern(frame),
        plot_target_by_month(frame),
        plot_target_by_location(frame),
        plot_raintoday(frame),
        plot_derived_distributions(frame),
        plot_correlation(frame),
        plot_outliers(frame),
    ]

    report = summary(frame)
    (config.REPORT_DIR / "eda_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    table = outlier_table(frame)
    (config.REPORT_DIR / "eda_tables.md").write_text(
        f"# EDA tables\n\nRows analysed: {len(frame):,}\n\n"
        f"## Outliers / skew\n\n{table}\n"
    )

    print(f"rows={report['rows']} figures={len(figures)} -> {config.FIGURES_DIR}")
    return report


def main() -> None:
    run()


if __name__ == "__main__":
    main()
