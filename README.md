# Rain in Australia

![tests](https://github.com/Noka993/rain-in-australia/actions/workflows/tests.yml/badge.svg)

Binary classification: predict whether it rains tomorrow (`RainTomorrow`) from
daily weather observations. 145,460 rows, 49 stations, 2007-11 … 2017-06.

Person 1 deliverables: data quality, feature engineering, Model 1, and the
handoff for the rest of the team.

## Dataset

[Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
(Kaggle). Fetch it without an API key:

```bash
.venv/bin/pip install kagglehub
.venv/bin/python -c "import kagglehub, shutil; p = kagglehub.dataset_download('jsphyg/weather-dataset-rattle-package'); shutil.copy(p + '/weatherAUS.csv', 'data/raw/weatherAUS.csv')"
```

Raw and processed data are git-ignored; regenerate with `rain-build`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,eda]"
```

## Commands

```bash
.venv/bin/rain-build                              # clean, engineer, 70/30 split, fit preprocessor
.venv/bin/rain-eda                                # EDA tables and slide figures
.venv/bin/rain-train --model knn --tune --plots   # Model 1 (k-NN, tuned)
.venv/bin/rain-train --model decision-tree --tune --plots
.venv/bin/rain-train --model logistic-regression --tune --plots
.venv/bin/rain-train --model gradient-boosting --tune --plots
.venv/bin/pytest
```

Artifacts: `data/processed/{train,val}.csv`, `models/preprocessor.joblib`,
`models/<model>.joblib`, `reports/{dataset.json,eda_summary.json,metrics_*.json}`,
`reports/figures/*.png`.

## Results (70/30 stratified split, 126 features)

| Model | CV ROC AUC | Val ROC AUC | Val AP | Val accuracy | Val F1 |
| --- | --- | --- | --- | --- | --- |
| k-NN (k=75, p=2, distance) — Model 1 | 0.8752 | **0.8808** | 0.7241 | 0.8502 | 0.5700 |
| Decision tree (depth 10, leaf 100, balanced) | 0.8507 | 0.8533 | 0.6792 | 0.7783 | 0.6068 |
| Gradient boosting (default, reference) | — | 0.8905 | 0.7494 | 0.8598 | 0.6362 |

22.4% of rows are positive, so always predicting `No` already scores 77.6%
accuracy; models are ranked by ROC AUC and average precision.

## Layout

```
data/raw/              raw dataset (not committed)
data/processed/        train.csv / val.csv handoff (not committed)
docs/                  dataset, feature spec, handoff, slide outline
src/rain_in_australia/
  config.py            paths and constants
  data.py              loading, cleaning, row ids, stratified split
  features.py          derived features, group imputer, preprocessing pipeline
  dataset.py           rain-build: writes splits + preprocessor
  eda.py               rain-eda: figures and summary tables
  train.py             rain-train: tuning, evaluation, metrics JSON
tests/                 synthetic-data unit tests
```

Details: [docs/dataset.md](docs/dataset.md),
[docs/feature_spec.md](docs/feature_spec.md),
[docs/handoff.md](docs/handoff.md), [docs/slides.md](docs/slides.md).

## Report and slides

* `docs/report-person1.md` — report section in Polish (dataset, EDA, features,
  Model 1, limitations).
* `slides/rain-in-australia-slides.pptx` — 12-slide deck (16:9, Polish),
  rebuilt with `.venv/bin/python slides/make_deck.py` from the local figures.

## License

MIT, see [LICENSE](LICENSE).
