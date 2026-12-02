# Rain in Australia

Binary classification: predict whether it rains tomorrow (`RainTomorrow`)
from daily weather observations.

## Dataset

[Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
(Kaggle). Download `weatherAUS.csv` and place it at:

```
data/raw/weatherAUS.csv
```

Raw and processed data are git-ignored; only the directory placeholders are tracked.

Or fetch it with `kagglehub` (no API key needed for this public dataset):

```bash
.venv/bin/pip install kagglehub
.venv/bin/python -c "import kagglehub, shutil; p = kagglehub.dataset_download('jsphyg/weather-dataset-rattle-package'); shutil.copy(p + '/weatherAUS.csv', 'data/raw/weatherAUS.csv')"
```

Baseline on the full dataset (gradient boosting, 142k rows): accuracy 0.86, ROC AUC 0.89.

## Layout

```
data/raw/          raw dataset (not committed)
data/processed/    cleaned/feature data (not committed)
notebooks/         exploratory notebooks
src/rain_in_australia/
  config.py        paths and constants
  data.py          loading, cleaning, splitting
  features.py      preprocessing pipeline (impute, scale, one-hot)
  train.py         training CLI, evaluation, model persistence
tests/             unit tests on synthetic data
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Train

```bash
.venv/bin/rain-train
# or
.venv/bin/python -m rain_in_australia.train --model gradient-boosting
```

Prints accuracy, ROC AUC and a classification report, then writes the fitted
pipeline to `models/model.joblib`.

## Test

```bash
.venv/bin/pytest
```
