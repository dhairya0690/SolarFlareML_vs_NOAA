Made by src/make_slide_tables.py from saved results only (no training, no re-scoring of models).

scores_by_split.csv: every day-1 forecast on each split, on the days where it has a forecast.
  bss = Brier skill score vs that split's own base rate.
  brier_boot_sd = standard deviation of the Brier score over 2000 month-block bootstrap resamples
  (how much the score would move with a different sample of months; for NOAA this is its only
  source of variation, because NOAA's forecast is a single fixed series).
  Train scores are in-sample for the learned models (they were fitted on those days).

seed_variation.csv: per-seed validation Brier of each network (each seed is one training run with a
  different random start). Validation was also the early-stopping set, so these are slightly optimistic.
  sd for the 10-fresh-seed rows comes from results/tune_*_final.csv (numpy std, ddof=0); the other
  rows use ddof=1.
