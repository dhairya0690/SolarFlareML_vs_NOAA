"""
Tables for the slides and the report, computed ONLY from saved results and saved predictions.
Nothing is trained or tuned here, and no forecast is changed.

Writes results/report_tables/:
  scores_by_split.csv    every day-1 forecast scored separately on train 1997-2014, validation 2015-2018,
                         test 2019-2025 and holdout 2026: Brier, Brier skill score (vs that split's own base
                         rate) and the month-block bootstrap standard deviation of the Brier score
                         (sampling uncertainty, 2000 resamples). Used for the over/underfitting check
                         (train vs validation vs test) and for the NOAA standard deviation.
  seed_variation.csv     run-to-run (random seed) variation of every network: per-seed validation Brier
                         mean, standard deviation, min, max, and the epoch each seed stopped at.
                         Sources: results/models/*_config.json and results/tune_*_final.csv.
  README.txt             what each column means

Run:  python src/make_slide_tables.py
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from features import ROOT  # noqa: E402
from test_final import load_day1  # noqa: E402

OUT = ROOT / "results" / "report_tables"
NB = 2000
SPLITS = [("train", "train 1997-2014"), ("val", "validation 2015-2018"), ("test", "test 2019-2025"),
          ("holdout_2026", "holdout 2026")]


def boot_sd(y, p, dates, n=NB, seed=0):
    """Standard deviation of the Brier score over month-block bootstrap resamples (same scheme as evaluate.py)."""
    blocks = ev._month_blocks(dates)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        vals.append(ev.brier(y[idx], p[idx]))
    return float(np.std(vals, ddof=1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_day1()
    fc = [c for c in d.columns if c not in ("y", "split")]

    rows = []
    for key, label in SPLITS:
        sub = d[d["split"].eq(key)]
        for c in fc:
            s = sub[["y", c]].dropna()
            if len(s) == 0:
                continue
            y, p = s["y"].values, s[c].values
            rows.append({"split": label, "forecast": c, "days": len(s), "flare_days": int(y.sum()),
                         "base_rate": y.mean(), "brier": ev.brier(y, p), "bss": ev.brier_skill(y, p),
                         "brier_boot_sd": boot_sd(y, p, s.index.values)})
        print(f"  scored {label}")
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "scores_by_split.csv", index=False)

    seeds = []
    for f in sorted(glob.glob(str(ROOT / "results" / "models" / "*_config.json"))):
        j = json.loads(Path(f).read_text())
        s = j.get("seeds")
        if not isinstance(s, list) or not s or not isinstance(s[0], dict) or "val_brier" not in s[0]:
            continue
        vb = np.array([x["val_brier"] for x in s], dtype=float)
        seeds.append({"model": Path(f).stem.replace("_config", ""), "source": f"results/models/{Path(f).name}",
                      "n_seeds": len(vb), "mean_val_brier": vb.mean(), "sd_val_brier": vb.std(ddof=1),
                      "min_val_brier": vb.min(), "max_val_brier": vb.max(),
                      "stopped_at_epoch": " ".join(str(x["best_epoch"]) for x in s),
                      "epochs_run": " ".join(str(x.get("epochs_run", "")) for x in s)})
    for name in ("mlp", "lstm"):
        f = ROOT / "results" / f"tune_{name}_final.csv"
        if f.exists():
            fz = pd.read_csv(f).query("role == 'frozen'").iloc[0]
            seeds.append({"model": f"{name} frozen settings, 10 fresh seeds 100-109",
                          "source": f"results/tune_{name}_final.csv", "n_seeds": 10,
                          "mean_val_brier": fz["seed_mean_brier"], "sd_val_brier": fz["seed_std"],
                          "min_val_brier": np.nan, "max_val_brier": np.nan,
                          "stopped_at_epoch": "", "epochs_run": ""})
    seeds = pd.DataFrame(seeds)
    seeds.to_csv(OUT / "seed_variation.csv", index=False)

    (OUT / "README.txt").write_text(
        "Made by src/make_slide_tables.py from saved results only (no training, no re-scoring of models).\n\n"
        "scores_by_split.csv: every day-1 forecast on each split, on the days where it has a forecast.\n"
        "  bss = Brier skill score vs that split's own base rate.\n"
        "  brier_boot_sd = standard deviation of the Brier score over 2000 month-block bootstrap resamples\n"
        "  (how much the score would move with a different sample of months; for NOAA this is its only\n"
        "  source of variation, because NOAA's forecast is a single fixed series).\n"
        "  Train scores are in-sample for the learned models (they were fitted on those days).\n\n"
        "seed_variation.csv: per-seed validation Brier of each network (each seed is one training run with a\n"
        "  different random start). Validation was also the early-stopping set, so these are slightly optimistic.\n"
        "  sd for the 10-fresh-seed rows comes from results/tune_*_final.csv (numpy std, ddof=0); the other\n"
        "  rows use ddof=1.\n")
    pd.set_option("display.width", 200)
    print(scores.pivot_table(index="forecast", columns="split", values="bss", sort=False).round(3).to_string())
    print(seeds.round(5).to_string(index=False))
    print(f"\nSaved {OUT.relative_to(ROOT)}/scores_by_split.csv, seed_variation.csv, README.txt")


if __name__ == "__main__":
    main()
