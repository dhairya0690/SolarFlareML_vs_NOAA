Report figures made by src/make_figures.py from saved results only (no training, no re-scoring).

fig01_timeline_splits.png: monthly share of M-flare days 1997-2026 with the train/validation/test/holdout splits
fig02_skill_all_forecasts_3periods.png: BSS with 95% CI for every day-1 forecast on validation, test and 2026 (all models, no selection)
fig03_paired_vs_noaa_3periods.png: Brier difference vs NOAA with 95% CI for every model, validation/test/2026
fig04_reliability_test.png: reliability diagram on test 2019-2025 (NOAA, LSTM, logistic, MLP)
fig05_leadtime_test.png: BSS vs lead time for C/M/X flares and storms, every forecast, test
fig06_yearly_test.png: BSS per test year with flare-day counts
fig07_allclear_test.png: share of days that can be declared all-clear vs allowed misses
fig08_hyperparameter_searches.png: sorted validation Brier of all MLP (150) and LSTM (60) random configurations vs frozen, logistic, NOAA
fig09_2026_monthly.png: monthly Brier in 2026, NOAA vs frozen and retrained models
