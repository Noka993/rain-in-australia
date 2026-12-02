# Slide outline (Person 1)

Numbers come from `reports/dataset.json`, `reports/eda_summary.json`,
`reports/metrics_*.json` and `reports/figures/`.

1. **Scope and division of work** — Person 1: data quality, feature engineering,
   Model 1; Person 2: models on the shared splits; Person 3: comparison/report.
2. **Dataset** — 145,460 x 23 raw, 49 stations, 10 years (2007-11 … 2017-06),
   3,267 rows without `RainTomorrow` dropped → 142,193 rows, 22.4% positive.
   Figure: none.
3. **Missing data** — `fig_missingness.png` + `fig_missingness_heatmap.png`:
   Sunshine 47.7%, Evaporation 42.8%, Cloud3pm 40.2%, Cloud9am 37.7%; 19 of 49
   stations never report Sunshine.
4. **Cleaning and imputation policy** — `fig_missing_pattern.png`: 27.7% of rows
   miss all four heavy columns, so no `dropna`; imputation chain
   Location x Month → Location → Month → global, fitted on train only.
5. **Class imbalance and metrics** — `fig_class_balance.png`: 22.4% positive,
   always-`No` = 77.6% accuracy, so ROC AUC / average precision / F1 lead.
6. **Eight engineered features** — table from `docs/feature_spec.md`; why
   differences are computed before imputation.
7. **Derived features by class** — `fig_distributions_by_class.png`,
   `fig_raintoday.png` (46.4% vs 15.2%), `fig_target_by_month.png`,
   `fig_target_by_location.png` (6.8% … 36.5%).
8. **Model 1 = k-NN** — standardisation is mandatory (Rainfall σ≈12 and 49
   one-hot `Location` dimensions otherwise dominate the distance);
   `fig_knn_k_curve.png`, chosen k=75, p=1, distance weights.
9. **Model 1 results** — `fig_roc_pr_knn.png`, `fig_confusion_knn.png`:
   val ROC AUC 0.8818, AP 0.7284, accuracy 0.8491, F1 0.5551,
   precision 0.819 / recall 0.420 at threshold 0.5.
10. **Tree vs k-NN vs reference** — decision tree (depth 10, leaf 100,
    balanced): AUC 0.8533, AP 0.6792, F1 0.6068, recall 0.763;
    gradient boosting reference: AUC 0.8905, AP 0.7494, F1 0.6362.
    Plus ablations from `docs/feature_spec.md`.
11. **Limitations** — random vs temporal split, 40–48% imputed columns,
    `Location` cardinality, single seed, k-NN tuning cost (~19 min).
12. **Handoff** — four artifacts, "never refit the preprocessor on val", one
    command to reproduce: `rain-build && rain-train --model knn --tune`.
