# Dataset: Rain in Australia

## Source

[Kaggle — Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
(`weatherAUS.csv`, 14 MB). Fetch with `kagglehub` (no API key needed):

```bash
.venv/bin/python -c "import kagglehub, shutil; p = kagglehub.dataset_download('jsphyg/weather-dataset-rattle-package'); shutil.copy(p + '/weatherAUS.csv', 'data/raw/weatherAUS.csv')"
```

Raw and processed data are git-ignored; regenerate with `rain-build`.

## Shape and target

| Fact | Value |
| --- | --- |
| Raw observations | 145,460 x 23 |
| Stations | 49 |
| Period | 2007-11-01 … 2017-06-25 (3,436 days) |
| Rows with missing `RainTomorrow` | 3,267 (2.2%), dropped |
| Rows after cleaning | 142,193 (0 duplicates) |
| Positive class (`Yes`) | 31,877 = **22.42%** |
| Always-`No` accuracy | **77.58%** |

The class imbalance is why accuracy is not used as the headline metric.

## Missing data

| Column | % missing | Note |
| --- | --- | --- |
| Sunshine | 47.7 | 19 of 49 stations never report it |
| Evaporation | 42.8 | |
| Cloud3pm | 40.2 | |
| Cloud9am | 37.7 | |
| Pressure9am / Pressure3pm | 9.9 / 9.8 | |
| WindDir9am, WindGustDir, WindGustSpeed | 7.0 / 6.6 / 6.5 | |
| everything else | ≤ 2.5 | |

39,443 rows (27.7%) miss **all four** heavy columns at once, so dropping
incomplete rows is not an option — it would delete a quarter of the data and
the stations that report least.

`RainToday` is informative: 46.4% of `Yes` rows rain tomorrow versus 15.2% of
`No` rows and 48.1% of the 1% missing rows.

Target rate varies from 6.8% (Woomera) to 36.5% (Portland) and from 19.3%
(January) to 26.9% (July), which is why `Location` and `Month`/`Season` are
kept as features.

## Cleaning policy

1. Drop rows without `RainTomorrow` (3,267) and exact duplicates (0).
2. Never drop rows for missing features; impute inside the pipeline instead.
3. Assign `row_id` after cleaning so train and validation rows are traceable.
4. Engineer derived features, then split 70/30 with `stratify=y`,
   `random_state=42` → **99,535 train / 42,658 validation**.
5. Fit imputation, scaling and encoding on the training split only.

## Artifacts

| Path | Content |
| --- | --- |
| `data/processed/train.csv` | 99,535 x 32, targets as `Yes`/`No`, NaNs preserved |
| `data/processed/val.csv` | 42,658 x 32, same schema |
| `models/preprocessor.joblib` | fitted engineering + imputation + encoding pipeline |
| `models/feature_names.json` | 31 input columns -> 126 transformed columns |
| `reports/dataset.json` | row counts, positive rate, library versions |
| `reports/eda_summary.json`, `reports/eda_tables.md` | EDA numbers |
| `reports/figures/*.png` | slide figures |

## Limitations

* The split is random, not temporal: 2017 rows can train a model evaluated on
  2009 rows. The brief asks for a stratified random split; a `Date`-ordered
  split is listed as future work.
* Two columns are imputed for roughly 40–48% of rows, so their contribution is
  partly synthetic.
