"""
FINAL TEST - score every frozen forecast on the sealed test years 2019-2025.

This script trains NOTHING and changes NO model. It only reads the prediction files that the
frozen models already wrote (data/processed/*_preds.parquet, which hold every day incl. test),
keeps the rows of one split, and scores them with src/evaluate.py.

Two modes:
    python src/test_final.py --split val     DRY RUN on validation 2015-2018. Safe to run any number of
                                             times. Must reproduce the known validation numbers
                                             (LSTM 0.0556, NOAA 0.0598). Use it to catch bugs first.
    python src/test_final.py --split test    THE test. Runs once. Refuses to run if the code or data has
                                             uncommitted changes, or if it has already been run.
                                             After a genuine BUG in this script (not a result you dislike):
                                             fix, commit, then  --split test --rerun-reason "bug: ..."

Pre-declared (results log, before opening test):
    PRIMARY   frozen day-1 LSTM (W=27, PyTorch, MPS, no NOAA input) vs NOAA, Brier, M-class day 1.
              Hypothesis: LSTM Brier < NOAA Brier. Verdict from paired month-block bootstrap 95% CI.
    SECONDARY all other day-1 models; all MAIN extension models on C/M/X/storm x day 1-3;
              storm benchmark = "NOAA Ap (calibrated)" (raw NOAA storm probability = different event).
    SENSITIVITY TUNED extension models vs MAIN.
    NOT SCORED mlp_tuned_preds and growth_*_preds (did not meet their declared rules);
              holdout_2026 (stays unopened).

Outputs go to results/test/ (or results/dryrun_val/ for --split val):
    log.txt, primary.csv, day1_metrics.csv, day1_pairs.csv, yearly.csv, allclear_curve.csv,
    horizon_metrics.csv, horizon_pairs.csv, tuned_vs_main.csv, coverage.csv, figures/*.png
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from features import PROCESSED, ROOT, TARGET  # noqa: E402

RESULTS = ROOT / "results"
NB = 2000                                   # bootstrap resamples (more than validation's 500: final numbers)
PRIMARY_MODEL, PRIMARY_REF = "LSTM (W=27)", "NOAA"
TASKS = [f"{c}_d{k}" for c in "CMXG" for k in (1, 2, 3)]
HORIZON_MODELS = ["Logistic", "MLP", "MLP+NOAA", "1D CNN", "LSTM", "2D map CNN", "TF LSTM"]

# day-1 prediction files, in this order (the primary LSTM file is loaded before the CPU copy, so it keeps
# the plain name; any later duplicate name gets the file tag added). None = take every forecast column.
DAY1_FILES = {
    "baseline_preds.parquet": {"B0_climatology": "Climatology", "B1_persistence": "Persistence",
                               "B2_NOAA": "NOAA", "B3_McIntosh": "McIntosh-Poisson", "B4_logistic": "Logistic"},
    "mlp_preds.parquet": None,
    "mlp_noaa_preds.parquet": None,
    "cnn_w27_preds.parquet": None,
    "lstm_w27_preds.parquet": None,
    "lstm_w27_cpu_preds.parquet": None,
    "lstm_w7_preds.parquet": None,
    "lstm_w27_noaa_preds.parquet": None,
    "map_cnn_preds.parquet": None,
    "tf_lstm_w27_preds.parquet": None,
}
YEARLY = ["LSTM (W=27)", "NOAA", "Logistic", "MLP"]


class Tee:
    """Print to the screen and to log.txt at the same time."""
    def __init__(self, path):
        self.f, self.out = open(path, "w"), sys.stdout

    def write(self, s):
        self.out.write(s); self.f.write(s)

    def flush(self):
        self.out.flush(); self.f.flush()


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def guard(split: str, rerun_reason: str | None) -> str:
    """Record the commit; for the real test, refuse dirty code/data or a second run without a reason."""
    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    dirty = git("status", "--porcelain", "--", "src", "data")
    tags = git("tag", "--points-at", "HEAD")
    if split != "test":
        return commit
    if dirty:
        sys.exit(f"STOP: uncommitted changes in src/ or data/:\n{dirty}\nCommit first, so the test is reproducible.")
    marker = RESULTS / "TEST_RUN_LOG.txt"
    if marker.exists() and not rerun_reason:
        sys.exit(f"STOP: the test has already been run (see {marker.relative_to(ROOT)}).\n"
                 "Only after fixing a genuine bug in this script: --rerun-reason \"bug: <what was wrong>\"")
    with open(marker, "a") as f:     # written BEFORE scoring, so every opening of the test is on record
        f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M} commit {commit} tags [{tags.replace(chr(10), ', ')}] "
                f"reason: {rerun_reason or 'first run'}\n")
    return commit


# --------------------------------------------------------------------------- loading
def load_day1() -> pd.DataFrame:
    base = pd.read_parquet(PROCESSED / "baseline_preds.parquet")
    out = pd.DataFrame({"y": base[TARGET], "split": base["split"]}, index=base.index)
    for f, rename in DAY1_FILES.items():
        d = pd.read_parquet(PROCESSED / f)
        if TARGET in d:              # every file must carry the same labels as the baseline file
            yy, yb = d[TARGET].reindex(out.index), out["y"]
            m = yy.notna() & yb.notna()
            assert (yy[m] == yb[m]).all(), f"{f}: labels differ from baseline_preds"
        for c in [c for c in d.columns if c not in (TARGET, "split", "y")]:
            if rename is not None and c not in rename:
                continue
            name = rename[c] if rename else c
            if name in out:
                name = f"{name} [{f.replace('_preds.parquet', '')}]"
            out[name] = d[c].reindex(out.index)
    cal, js = PROCESSED / "calibrated_preds.parquet", RESULTS / "models" / "calibrators.json"
    if cal.exists() and js.exists():     # recalibrated versions (calibrators fitted on validation only)
        best, c = json.loads(js.read_text())["best"], pd.read_parquet(cal)
        for m, meth in best.items():
            if meth != "raw" and f"{m}|{meth}" in c:
                out[f"{m} (recal. {meth})"] = c[f"{m}|{meth}"].reindex(out.index)
    if PRIMARY_MODEL not in out or PRIMARY_REF not in out:
        sys.exit(f"STOP: primary columns missing. Found: {[c for c in out if c not in ('y', 'split')]}")
    return out


# --------------------------------------------------------------------------- scoring helpers
def score(sub: pd.DataFrame, cols) -> pd.DataFrame:
    y, dates = sub["y"].values, sub.index.values
    rows = []
    for c in cols:
        lo, hi = ev.bootstrap(y, sub[c].values, dates, n_boot=NB)
        rows.append({"forecast": c, **ev.evaluate(y, sub[c].values), "bss_ci_low": lo, "bss_ci_high": hi})
    return pd.DataFrame(rows)


def pair(sub: pd.DataFrame, a: str, b: str) -> dict:
    c = ev.compare(sub["y"].values, sub[a].values, sub[b].values, sub.index.values, metric=ev.brier, n_boot=NB)
    verdict = "better" if c["ci_high"] < 0 else "worse" if c["ci_low"] > 0 else "n.s."
    return {"model": a, "vs": b, "brier_diff": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
            "verdict": verdict}


def coverage(df: pd.DataFrame, cols, where: str) -> list[dict]:
    n = len(df)
    return [{"where": where, "forecast": c, "days": n, "missing": int(df[c].isna().sum())} for c in cols]


SHOW = ["forecast", "n", "base_rate", "brier", "bss", "bss_ci_low", "bss_ci_high", "auc", "ece", "tss",
        "allclear_5pct", "allclear_10pct"]


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--rerun-reason", default=None)
    args = ap.parse_args()

    commit = guard(args.split, args.rerun_reason)
    out_dir = RESULTS / ("test" if args.split == "test" else "dryrun_val")
    figs = out_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out_dir / "log.txt")
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    years = "2019-2025" if args.split == "test" else "2015-2018"
    print(f"=== FINAL SCORING on {args.split.upper()} {years} | commit {commit} | "
          f"{dt.datetime.now():%Y-%m-%d %H:%M} | bootstrap {NB} month-block resamples ===")
    cov = []

    # ---------------- day 1 ----------------
    d1 = load_day1()
    d1 = d1[d1["split"].eq(args.split)].drop(columns="split")
    assert len(d1) and not d1.index.year.isin([2026]).any(), "holdout days leaked in"
    fc1 = [c for c in d1.columns if c != "y"]
    cov += coverage(d1, ["y"] + fc1, "day1")

    # PRIMARY (only the two forecasts' common days)
    sub = d1[["y", PRIMARY_MODEL, PRIMARY_REF]].dropna()
    print(f"\n##### PRIMARY (pre-declared): {PRIMARY_MODEL} vs {PRIMARY_REF}, M-class flare on day 1, Brier #####")
    print(f"days scored {len(sub)} of {len(d1)} | flare days {int(sub['y'].sum())} | base rate {sub['y'].mean():.4f}")
    prim = score(sub, [PRIMARY_MODEL, PRIMARY_REF])
    print(prim[SHOW].round(4).to_string(index=False))
    pp = pair(sub, PRIMARY_MODEL, PRIMARY_REF)
    print(f"\nBrier difference LSTM - NOAA = {pp['brier_diff']:+.5f}  95% CI [{pp['ci_low']:+.5f}, {pp['ci_high']:+.5f}]")
    print("RESULT:", {"better": "LSTM significantly BETTER than NOAA (hypothesis supported)",
                      "worse": "LSTM significantly WORSE than NOAA (hypothesis rejected)",
                      "n.s.": "no significant difference (hypothesis not supported)"}[pp["verdict"]])
    if args.split == "val":
        print("dry-run check: frozen validation Brier was LSTM 0.0556, NOAA 0.0598 -> the rows above must match")
    pd.DataFrame([{**r, **pp} for r in prim.to_dict("records")]).to_csv(out_dir / "primary.csv", index=False)

    # all day-1 forecasts on their common days
    sub1 = d1.dropna()
    print(f"\n##### SECONDARY: all day-1 forecasts, common days {len(sub1)} of {len(d1)} #####")
    m1 = score(sub1, fc1)
    print(m1.sort_values("brier")[SHOW].round(4).to_string(index=False))
    pairs1 = [pair(sub1, c, r) for c in fc1 for r in ("NOAA", "Logistic", "Climatology")
              if c != r and c not in ("Climatology", "Persistence")]
    pairs1 = pd.DataFrame(pairs1)
    print("\nPaired Brier difference (negative = model better):")
    print(pairs1.round(5).to_string(index=False))
    m1.to_csv(out_dir / "day1_metrics.csv", index=False); pairs1.to_csv(out_dir / "day1_pairs.csv", index=False)

    # per year
    yc = [c for c in YEARLY if c in d1]
    suby = d1[["y"] + yc].dropna()
    rows = []
    for yr, g in suby.groupby(suby.index.year):
        r = {"year": yr, "days": len(g), "flare_days": int(g["y"].sum())}
        for c in yc:
            r[f"bss {c}"] = ev.brier_skill(g["y"].values, g[c].values)
        p = pair(g, PRIMARY_MODEL, PRIMARY_REF)
        r.update({"LSTM-NOAA brier": p["brier_diff"], "ci_low": p["ci_low"], "ci_high": p["ci_high"],
                  "verdict": p["verdict"]})
        rows.append(r)
    yearly = pd.DataFrame(rows)
    print("\n##### Per year (skill vs that year's own base rate; quiet years have very few flare days) #####")
    print(yearly.round(4).to_string(index=False))
    yearly.to_csv(out_dir / "yearly.csv", index=False)

    # all-clear curve and reliability
    misses = np.round(np.arange(0.0, 0.205, 0.01), 2)
    ac = pd.DataFrame({"max_miss": misses, **{c: [ev.all_clear(suby["y"], suby[c], m)["clear_frac"] for m in misses]
                                               for c in yc}})
    print("\n##### All-clear: share of days declared clear while missing at most X of flare days #####")
    print(ac[ac["max_miss"].isin([0.01, 0.05, 0.10, 0.20])].round(3).to_string(index=False))
    ac.to_csv(out_dir / "allclear_curve.csv", index=False)
    plot_allclear(ac, yc, figs / "allclear_curve.png", years)
    ev.plot_reliability({c: suby[c].values for c in yc}, suby["y"].values, figs / "reliability_day1.png",
                        title=f"Reliability, M-class day 1 ({args.split} {years})")
    plot_yearly(yearly, yc, figs / "yearly_bss.png")

    # ---------------- extension grid ----------------
    hm, hp, tv = [], [], []
    for task in TASKS:
        main_ = pd.read_parquet(PROCESSED / f"horizon_{task}_preds.parquet")
        main_ = main_[main_["split"].eq(args.split)].drop(columns="split")
        fc = [c for c in main_.columns if c != "y"]
        cov += coverage(main_, ["y"] + fc, task)
        sub = main_.dropna()
        m = score(sub, fc); m.insert(0, "task", task); hm.append(m)
        refs = [r for r in ("NOAA Ap (calibrated)" if task.startswith("G") else "NOAA", "Logistic", "Climatology")
                if r in fc]
        for c in [c for c in fc if c in HORIZON_MODELS]:
            for r in refs:
                if r != c:
                    hp.append({"task": task, **pair(sub, c, r)})
        tf = PROCESSED / f"horizon_tuned_{task}_preds.parquet"
        if tf.exists():
            tu = pd.read_parquet(tf)
            tu = tu[tu["split"].eq(args.split)]
            for c in [c for c in ("MLP", "1D CNN", "LSTM", "2D map CNN") if c in tu and c in main_]:
                both = pd.DataFrame({"y": main_["y"], "tuned": tu[c].reindex(main_.index), "main": main_[c]}).dropna()
                tv.append({"task": task, **pair(both, "tuned", "main"), "model": c})
        print(f"  scored {task}: {len(sub)} common days, {int(sub['y'].sum())} event days")
    hm, hp, tv = pd.concat(hm), pd.DataFrame(hp), pd.DataFrame(tv)
    print("\n##### SECONDARY: Brier skill score by task (higher = better) #####")
    print(hm.pivot_table(index="forecast", columns="task", values="bss", sort=False)[TASKS].round(3).to_string())
    print("\nAUC:")
    print(hm.pivot_table(index="forecast", columns="task", values="auc", sort=False)[TASKS].round(3).to_string())
    print("\nAll-clear at 5% miss:")
    print(hm.pivot_table(index="forecast", columns="task", values="allclear_5pct", sort=False)[TASKS]
          .round(2).to_string())
    print("\nPaired Brier vs references (negative = model better). Storms use NOAA Ap (calibrated).")
    print(hp.round(5).to_string(index=False))
    n_tests, n_sig = len(hp), int((hp["verdict"] != "n.s.").sum())
    print(f"\n{n_sig} of {n_tests} secondary comparisons significant; about {0.05 * n_tests:.0f} expected by chance alone.")
    print("\n##### SENSITIVITY: tuned minus main (negative = tuning helped) #####")
    print(tv.round(5).to_string(index=False))
    hm.to_csv(out_dir / "horizon_metrics.csv", index=False); hp.to_csv(out_dir / "horizon_pairs.csv", index=False)
    tv.to_csv(out_dir / "tuned_vs_main.csv", index=False)
    plot_horizon(hm, figs / "horizon_bss.png", years)

    cov = pd.DataFrame(cov)
    cov.to_csv(out_dir / "coverage.csv", index=False)
    gaps = cov[cov["missing"] > 0]
    print("\n##### Coverage: forecasts with missing days (those days are dropped from comparisons) #####")
    print(gaps.to_string(index=False) if len(gaps) else "none")
    print(f"\nSaved everything in {out_dir.relative_to(ROOT)}/")


# --------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_allclear(ac, cols, path, years):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in cols:
        ax.plot(100 * ac["max_miss"], 100 * ac[c], marker="o", ms=3, label=c)
    ax.set_xlabel("flare days allowed to be missed (%)"); ax.set_ylabel("days declared all-clear (%)")
    ax.set_title(f"All-clear capability, M-class day 1 ({years})"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_yearly(yearly, cols, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(yearly["year"] + (i - (len(cols) - 1) / 2) * w, yearly[f"bss {c}"], w, label=c)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Brier skill score"); ax.set_title("Skill per year, M-class day 1"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_horizon(hm, path, years):
    plt = _plt()
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=False)
    for ax, cls, name in zip(axes, "CMXG", ["C-class flare", "M-class flare", "X-class flare", "Storm (Ap>=30)"]):
        t = hm[hm["task"].str.startswith(cls)]
        for f in t["forecast"].unique():
            if f == "NOAA" and cls == "G":
                continue                                  # different event definition: not plotted
            s = t[t["forecast"].eq(f)].set_index("task").reindex([f"{cls}_d{k}" for k in (1, 2, 3)])
            ref = f in ("NOAA", "NOAA Ap (calibrated)", "Climatology", "Persistence", "Recurrence (27 d)")
            ax.plot([1, 2, 3], s["bss"], marker="o", ms=4, lw=2.2 if ref else 1.2, ls="--" if ref else "-",
                    label=f)
        ax.axhline(0, color="k", lw=0.8); ax.set_xticks([1, 2, 3]); ax.set_xlabel("lead (days)")
        ax.set_title(name); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Brier skill score")
    axes[-1].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"Skill by lead time ({years})"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
