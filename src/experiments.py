"""
Diagnostic experiments on the VALIDATION years (2015-2018). They explain the results; they do NOT
change or replace any frozen model, and the test years are never touched.

    ablation   Which information matters? Logistic + MLP trained on all 35 features, on each feature
               group alone, and with each group removed.
                   region   (18) sunspot-region statistics from the SRS
                   history  (15) recent flare counts and sizes
                   activity  (2) F10.7 radio flux (overall solar activity)
    learning   Is the model data-limited? Train on only the most recent N training years
               (N = 2, 4, 6, 9, 12, 18 -> 2013-2014 ... 1997-2014) and score on validation.
    window     How much history helps? LSTM (frozen settings: 64 units, dropout 0.3) with
               W = 1, 3, 7, 14, 27, 54 days of history.

MLP settings are the frozen step-1 ones (64-32 hidden, dropout 0.1); 3 seeds each.
Run:
    python src/experiments.py ablation
    python src/experiments.py learning
    python src/experiments.py window --device mps        (or --device cuda on the Dell)
Outputs: results/exp_<name>.csv and results/figures/exp_<name>.png
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from features import (ACTIVITY_FEATURES, ALL_FEATURES, HISTORY_FEATURES, REGION_FEATURES, ROOT,  # noqa: E402
                      TARGET, Standardizer, load_daily, transform)

RESULTS, FIGS = ROOT / "results", ROOT / "results" / "figures"
MLP_CFG = {"hidden": (64, 32), "dropout": 0.1, "lr": 1e-3, "wd": 1e-4, "batch": 256}
REFS = {"NOAA": 0.0598, "logistic, all 35": 0.0566}
GROUPS = {"region": REGION_FEATURES, "history": HISTORY_FEATURES, "activity": ACTIVITY_FEATURES}


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGS.mkdir(parents=True, exist_ok=True)
    return plt


def tabular(df, feats, train_mask):
    """Same preprocessing as the frozen models; scaling fitted on the training rows actually used."""
    X = transform(df, feats)
    sc = Standardizer().fit(X[train_mask])
    return sc(X).values.astype(np.float32)


def fit_logistic(X, y, tr, va):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1.0, max_iter=5000).fit(X[tr], y[tr])
    return ev.brier(y[va], m.predict_proba(X[va])[:, 1])


def fit_mlp(X, y, tr, va, seeds=(0, 1, 2)):
    import torch
    from train_torch import train_one
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return [train_one(t(X[tr]), t(y[tr]), t(X[va]), t(y[va]), MLP_CFG, s, torch.device("cpu"))[1]["val_brier"]
            for s in seeds]


def ablation(df):
    y = df[TARGET].values.astype(np.float32)
    tr, va = df["split"].eq("train").values, df["split"].eq("val").values
    runs = {"all 35 features": ALL_FEATURES}
    for g, f in GROUPS.items():
        runs[f"only {g} ({len(f)})"] = f
    for g, f in GROUPS.items():
        runs[f"all except {g}"] = [x for x in ALL_FEATURES if x not in f]
    rows = []
    for name, feats in runs.items():
        X = tabular(df, feats, tr)
        lg, ml = fit_logistic(X, y, tr, va), fit_mlp(X, y, tr, va)
        rows.append({"run": name, "n_features": len(feats), "logistic": lg, "mlp_mean": np.mean(ml), "mlp_std": np.std(ml)})
        print(f"  {name:24s} logistic {lg:.4f} | MLP {np.mean(ml):.4f} +/- {np.std(ml):.4f}")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "exp_ablation.csv", index=False)
    plt = plt_()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    yy = np.arange(len(out))
    ax.barh(yy - 0.2, out["logistic"], 0.4, label="logistic")
    ax.barh(yy + 0.2, out["mlp_mean"], 0.4, xerr=out["mlp_std"], label="MLP (3 seeds)")
    ax.axvline(REFS["NOAA"], color="k", ls=":", lw=1, label="NOAA")
    ax.set_yticks(yy, out["run"]); ax.invert_yaxis()
    lo = min(out["logistic"].min(), out["mlp_mean"].min())
    ax.set_xlim(lo - 0.002, max(out["logistic"].max(), out["mlp_mean"].max(), REFS["NOAA"]) + 0.002)
    ax.set_xlabel("validation Brier (lower = better)"); ax.set_title("Which information matters? (val 2015-2018)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIGS / "exp_ablation.png", dpi=150); plt.close(fig)


def learning(df):
    y = df[TARGET].values.astype(np.float32)
    va = df["split"].eq("val").values
    rows = []
    for n in (2, 4, 6, 9, 12, 18):
        tr = (df["split"].eq("train") & (df.index.year >= 2015 - n)).values
        X = tabular(df, ALL_FEATURES, tr)
        lg, ml = fit_logistic(X, y, tr, va), fit_mlp(X, y, tr, va)
        rows.append({"train_years": n, "first_year": 2015 - n, "train_days": int(tr.sum()), "train_M_share": y[tr].mean(),
                     "logistic": lg, "mlp_mean": np.mean(ml), "mlp_std": np.std(ml)})
        print(f"  last {n:2d} years ({2015 - n}-2014, {tr.sum():5d} days, {y[tr].mean():.0%} M-days): "
              f"logistic {lg:.4f} | MLP {np.mean(ml):.4f} +/- {np.std(ml):.4f}")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "exp_learning_curve.csv", index=False)
    plt = plt_()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(out["train_years"], out["logistic"], "o-", label="logistic")
    ax.errorbar(out["train_years"], out["mlp_mean"], yerr=out["mlp_std"], marker="s", capsize=3, label="MLP (3 seeds)")
    ax.axhline(REFS["NOAA"], color="k", ls=":", lw=1, label="NOAA")
    ax.set_xlabel("years of training data (most recent first)"); ax.set_ylabel("validation Brier (lower = better)")
    ax.set_title("Does more training data help? (val 2015-2018)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "exp_learning_curve.png", dpi=150); plt.close(fig)


def window(df_all, device_name):
    import torch
    from models_torch import RNN
    from train_seq import make_windows
    from train_torch import pick_device, train_one
    device = pick_device(device_name)
    print(f"LSTM on {device}")
    df = df_all[df_all[TARGET].notna()]
    sc = Standardizer().fit(transform(df_all[df_all["split"].eq("train")], ALL_FEATURES))
    y = torch.tensor(df[TARGET].values, dtype=torch.float32)
    tr, va = torch.tensor(df["split"].eq("train").values), torch.tensor(df["split"].eq("val").values)
    cfg = {"hidden": 64, "dropout": 0.3, "lr": 1e-3, "wd": 1e-4, "batch": 256}
    rows, t0 = [], time.time()
    for W in (1, 3, 7, 14, 27, 54):
        X = torch.tensor(make_windows(df_all, ALL_FEATURES, sc, df.index, W))
        sc_ = [train_one(X[tr], y[tr], X[va], y[va], cfg, s, device,
                         build=lambda n, c: RNN(n, c["hidden"], c["dropout"]))[1]["val_brier"] for s in (0, 1, 2)]
        rows.append({"window_days": W, "mean": np.mean(sc_), "std": np.std(sc_), "seeds": str([round(v, 4) for v in sc_])})
        print(f"  W={W:2d} days: val Brier {np.mean(sc_):.4f} +/- {np.std(sc_):.4f}   [{(time.time() - t0) / 60:.1f} min]")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "exp_window.csv", index=False)
    plt = plt_()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.errorbar(out["window_days"], out["mean"], yerr=out["std"], marker="o", capsize=3, label="LSTM (3 seeds)")
    for v, lab, ls in [(REFS["logistic, all 35"], "logistic, 1 day", "--"), (REFS["NOAA"], "NOAA", ":")]:
        ax.axhline(v, color="grey", ls=ls, lw=1, label=lab)
    ax.axvline(27, color="tab:green", lw=0.8, alpha=0.6, label="one solar rotation (27 d)")
    ax.set_xscale("log"); ax.set_xticks(out["window_days"], out["window_days"])
    ax.set_xlabel("days of history given to the LSTM"); ax.set_ylabel("validation Brier (lower = better)")
    ax.set_title("How much history helps? (val 2015-2018)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "exp_window.png", dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["ablation", "learning", "window"])
    ap.add_argument("--device", default="auto", help="for the LSTM window experiment: auto | cpu | cuda | mps")
    args = ap.parse_args()
    df_all = load_daily()
    df = df_all[df_all[TARGET].notna()]
    t0 = time.time()
    print(f"experiment: {args.experiment} (validation 2015-2018 only; frozen models untouched)")
    if args.experiment == "ablation":
        ablation(df)
    elif args.experiment == "learning":
        learning(df)
    else:
        window(df_all, args.device)
    print(f"done in {(time.time() - t0) / 60:.1f} min. Saved results/exp_*.csv and results/figures/exp_*.png")


if __name__ == "__main__":
    main()
