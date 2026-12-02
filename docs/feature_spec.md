# Feature specification

Eight columns are derived from the raw observations by
`rain_in_australia.features.add_engineered_features`. The function is
row-wise (no statistics), idempotent, and is the first step of
`build_preprocessor`, so raw frames and already-engineered CSV snapshots
produce identical output.

| # | Column | Formula | dtype | Missing | Rationale |
| --- | --- | --- | --- | --- | --- |
| 1 | `TempRange` | `MaxTemp - MinTemp` | float32 | group median | daily amplitude |
| 2 | `PressureChange` | `Pressure3pm - Pressure9am` | float32 | group median | pressure fall during the day; strongest derived signal |
| 3 | `HumidityChange` | `Humidity3pm - Humidity9am` | float32 | group median | positive = air moistening |
| 4 | `TempChange3pm9am` | `Temp3pm - Temp9am` | float32 | group median | heating rate |
| 5 | `WindSpeedDiff` | `WindSpeed3pm - WindSpeed9am` | float32 | group median | wind change |
| 6 | `Month` | `Date.dt.month` | int8 | never | seasonality, kept numeric for EDA |
| 7 | `Season` | month → Summer/Autumn/Winter/Spring | object | never | one-hot; removes the 12→1 discontinuity |
| 8 | `MissingHeavy` | number of missing among `Evaporation`, `Sunshine`, `Cloud9am`, `Cloud3pm` | int8 | never | proxies station instrumentation |

## Rules

* **Differences are computed before imputation**, from raw components. A
  difference is `NaN` when either input is missing; imputing first and then
  subtracting would invent signal.
* **Raw components are kept.** `Pressure9am`'s absolute level matters, trees
  are immune to collinearity, and the duplicate directions are 5 of 126
  dimensions for kNN. An ablation measures the cost instead of assuming it.
* **`log1p` only on non-negative skewed columns**: `Rainfall`, `Evaporation`,
  `Sunshine`, `WindGustSpeed`. Applying it to signed differences produces
  `-inf` and `SimpleImputer` then raises.
* `Date` and `row_id` are dropped by `feature_columns`; `row_id` exists only
  to keep train/validation rows traceable.

## Preprocessing order (all fitted on the training split)

```
FeatureEngineer (rows 1-8)
  -> GroupMedianImputer   Location x Month (n>=30) -> Location -> Month -> global
  -> ColumnTransformer    log1p(Rainfall, Evaporation, Sunshine, WindGustSpeed)
                          median impute + StandardScaler (numeric)
                          most-frequent impute + OneHotEncoder (Location,
                          WindGust*, Season, RainToday)
```

Result: 31 input columns → **126** transformed columns, no NaN, all finite.

## Measured effect (gradient boosting, default params, single split)

| Variant | ROC AUC | Average precision |
| --- | --- | --- |
| full pipeline | 0.8907 | 0.7495 |
| without the 5 derived differences | 0.8883 | 0.7449 |
| global median instead of Location/Month medians | 0.8909 | 0.7501 |
| without `RainToday` | 0.8907 | 0.7495 |

The differences add ~0.002 AUC; group-wise imputation is not better than the
global median on this dataset (it is kept because the brief requires it);
`RainToday` is redundant given continuous `Rainfall` — the booster never
splits on it, so removing it changes nothing.
