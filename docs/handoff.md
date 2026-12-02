# Handoff: using the prepared data (Person 2)

Everything below is produced by one command:

```bash
.venv/bin/rain-build
```

It writes the splits, the fitted preprocessor and the feature-name map, and is
idempotent (fixed `RANDOM_STATE=42`).

## Artifacts

| Path | Shape / content |
| --- | --- |
| `data/processed/train.csv` | 99,535 x 32 — `row_id`, `Date`, 21 raw features, 8 derived, `RainTomorrow` |
| `data/processed/val.csv` | 42,658 x 32 — identical schema, disjoint `row_id` |
| `models/preprocessor.joblib` | `Pipeline(engineer → group impute → encode)`, fitted on train only |
| `models/feature_names.json` | `input` (31), `output` (126), `excluded` (`Date`, `row_id`) |

NaNs are **preserved** in the CSVs: imputation is part of the pipeline, so it
is fitted per model run and never leaks validation statistics.

## Loading

```python
import joblib
import pandas as pd
from rain_in_australia import config, data

train = pd.read_csv(config.TRAIN_FILE)
val = pd.read_csv(config.VAL_FILE)
X_tr, y_tr = data.split_xy(train)
X_va, y_va = data.split_xy(val)

pre = joblib.load(config.PREPROCESSOR_FILE)   # already fitted on train only
A, B = pre.transform(X_tr), pre.transform(X_va)  # (99535, 126), (42658, 126)
```

`y` is 0/1 with `Yes` → 1.

## Rules

1. **Never fit the preprocessor on validation data**, and never refit it on
   `train + val`.
2. For your own CV/tuning, wrap it in a pipeline so each fold refits the
   imputer and scaler:

   ```python
   from sklearn.pipeline import Pipeline
   from rain_in_australia import features

   pipe = Pipeline([("pre", features.build_preprocessor(X_tr)), ("model", MyModel())])
   ```

   Reusing cached `A`/`B` is fine for quick sweeps, but say so in the report.
3. Need a different scaler (e.g. `RobustScaler` for kNN)? Add it **after** the
   preprocessor in your own pipeline; do not edit the shared one.
4. Keep the same `RANDOM_STATE` for folds so model comparisons are paired.
5. `preprocessor.joblib` is tied to the library versions in
   `reports/dataset.json` (`environment`). Rebuild if
   `sklearn`/`pandas` differ on your machine.

## Reproducing Person 1's numbers

```bash
.venv/bin/rain-build
.venv/bin/rain-train --model decision-tree --tune --plots   # ~40 s
.venv/bin/rain-train --model knn --tune --plots             # ~19 min
.venv/bin/rain-train --model gradient-boosting              # ~3 s, reference
.venv/bin/rain-eda                                          # figures + tables
```

Metrics land in `reports/metrics_<model>.json`, CV tables in
`reports/cv_<model>.json`, fitted models in `models/<model>.joblib`.
