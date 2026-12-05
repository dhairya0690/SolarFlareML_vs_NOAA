"""
Step 4: sequence models (1D CNN, LSTM, GRU) that read the last W days instead of one day.

Why: the MLP showed the limit is the information in one day's 35 numbers. A sequence model sees
how those numbers evolved over the last W days (default 27 = one solar rotation), which is the
one source of new information we have not tried yet.

Inputs for day D: a W x F table. Row t = the standardised features of day D-W+1+t, all known by
21:00 UTC on that day, so there is no look-ahead. Days missing from the archive are filled with
zeros (= the training average after scaling), and an extra "row_present" column says which rows
are real. Labels are never inside the window.

Training, search, early stopping and the 5-seed ensemble are the same as for the MLP (step 1),
so differences come from the architecture and the history, nothing else.

Run on the Mac first:
    python src/train_seq.py --model cnn --quick     time one run; prints a full-run estimate
    python src/train_seq.py --model cnn             full: 4 configs x 3 seeds + 5-seed ensemble
    python src/train_seq.py --model lstm --quick
    python src/train_seq.py --model lstm
Options: --noaa (add NOAA's forecast as an input), --window 7 (shorter history),
         --model gru, --device cpu|cuda|mps

Outputs are named after the run, e.g. cnn_w27, lstm_w27_noaa:
    results/<tag>_search.csv, <tag>_metrics.csv, <tag>_vs_others.csv
    results/figures/<tag>_reliability_val.png, results/models/<tag>_*, data/processed/<tag>_preds.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from features import (ALL_FEATURES, NOAA, PROCESSED, ROOT, TARGET, Standardizer,  # noqa: E402
                      load_daily, transform)

RESULTS, MODELS, FIGS = ROOT / "results", ROOT / "results" / "models", ROOT / "results" / "figures"

BASE = {"lr": 1e-3, "wd": 1e-4, "batch": 256}
GRIDS = {
    "cnn": [{**BASE, "channels": c, "dropout": d} for c in (16, 32) for d in (0.1, 0.3)],
    "lstm": [{**BASE, "hidden": h, "dropout": d} for h in (32, 64) for d in (0.1, 0.3)],
}
GRIDS["gru"] = GRIDS["lstm"]


def make_windows(df_all: pd.DataFrame, feats: list, sc: Standardizer, sample_dates, W: int) -> np.ndarray:
    """Return an array (n_samples, W, n_features + 1): the last W days up to and including each date."""
    calendar = pd.date_range(df_all.index.min(), df_all.index.max(), freq="D")
    Xs = sc(transform(df_all, feats)).reindex(calendar)          # missing archive days -> NaN rows
    present = Xs.notna().all(axis=1).astype(float)
    Xs = Xs.fillna(0.0)
    Xs["row_present"] = present
    arr = np.vstack([np.zeros((W - 1, Xs.shape[1])), Xs.values]).astype(np.float32)  # pad the start
    win = np.lib.stride_tricks.sliding_window_view(arr, W, axis=0)  # (n_days, F, W); win[i] ends on day i
    pos = calendar.get_indexer(pd.DatetimeIndex(sample_dates))
    assert (pos >= 0).all()
    return np.ascontiguousarray(win[pos].transpose(0, 2, 1))       # (n, W, F)


def main() -> None:
    import torch
    from models_torch import CNN1D, RNN
    from train_torch import pick_device, predict, train_one

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cnn", "lstm", "gru"])
    ap.add_argument("--window", type=int, default=27, help="days of history (27 = one solar rotation)")
    ap.add_argument("--noaa", action="store_true", help="add NOAA's day-1 forecast as an input")
    ap.add_argument("--quick", action="store_true", help="1 config, 1 seed; prints a full-run time estimate")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--suffix", default="", help="extra tag for repeat runs, e.g. cpu (keeps frozen files untouched)")
    args = ap.parse_args()
    device = pick_device(args.device)
    tag = f"{args.model}_w{args.window}" + ("_noaa" if args.noaa else "") + (f"_{args.suffix}" if args.suffix else "")
    label = {"cnn": "1D CNN", "lstm": "LSTM", "gru": "GRU"}[args.model] + f" (W={args.window})" + \
        (" +NOAA" if args.noaa else "") + (f" [{args.suffix}]" if args.suffix else "")
    print(f"PyTorch {torch.__version__} on {device} | run: {tag}")

    # ---- data ----
    df_all = load_daily().copy()
    feats = list(ALL_FEATURES)
    if args.noaa:
        pn = (df_all[NOAA] / 100.0).clip(0.005, 0.995)
        df_all["noaa_logit"] = np.log(pn / (1 - pn))
        feats.append("noaa_logit")
    sc = Standardizer().fit(transform(df_all[df_all["split"].eq("train")], feats))
    df = df_all[df_all[TARGET].notna()]                     # days we can learn from / score
    t0 = time.time()
    Xs = torch.tensor(make_windows(df_all, feats, sc, df.index, args.window))
    y = torch.tensor(df[TARGET].values, dtype=torch.float32)
    tr = torch.tensor(df["split"].eq("train").values)
    va = torch.tensor(df["split"].eq("val").values)
    Xtr, ytr, Xva, yva = Xs[tr], y[tr], Xs[va], y[va]
    print(f"windows {tuple(Xs.shape)} built in {time.time() - t0:.1f} s | train {len(Xtr)} | val {len(Xva)}")

    def build(n_in, cfg):
        if args.model == "cnn":
            return CNN1D(n_in, cfg["channels"], cfg["dropout"])
        return RNN(n_in, cfg["hidden"], cfg["dropout"], cell=args.model)

    def name(cfg):
        size = f"channels={cfg['channels']}" if args.model == "cnn" else f"hidden={cfg['hidden']}"
        return f"{size} dropout={cfg['dropout']}"

    grid = GRIDS[args.model]
    if args.quick:
        t1 = time.time()
        _, info, _ = train_one(Xtr, ytr, Xva, yva, grid[-1], 0, device, build=build)
        per_run = time.time() - t1
        n_runs = len(grid) * 3 + 5
        print(f"\nQuick run ({name(grid[-1])}): val Brier {info['val_brier']:.4f}, "
              f"stopped at epoch {info['best_epoch']} of {info['epochs_run']}, took {per_run:.0f} s")
        print(f"Estimated full run: {n_runs} trainings x ~{per_run:.0f} s = about {n_runs * per_run / 60:.0f} min "
              f"on {device}")
        print("(Reference to beat: logistic 0.0566, MLP 0.0567, MLP+NOAA 0.0561, NOAA 0.0598)")
        return

    # ---- 1) search on the validation years ----
    rows, t1 = [], time.time()
    for cfg in grid:
        scores = []
        for s in (0, 1, 2):
            _, info, _ = train_one(Xtr, ytr, Xva, yva, cfg, s, device, build=build)
            scores.append(info["val_brier"])
            rows.append({"config": name(cfg), "seed": s, **info})
        print(f"  {name(cfg):28s} val Brier {np.mean(scores):.4f} +/- {np.std(scores):.4f}   "
              f"[{(time.time() - t1) / 60:.1f} min so far]")
    search = pd.DataFrame(rows)
    best_name = search.groupby("config")["val_brier"].mean().idxmin()
    best_cfg = next(c for c in grid if name(c) == best_name)
    print(f"best config: {best_name}")

    # ---- 2) final 5-seed ensemble ----
    MODELS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    probs, seed_info = [], []
    for s in range(5):
        model, info, _ = train_one(Xtr, ytr, Xva, yva, best_cfg, s, device, build=build)
        probs.append(predict(model, Xs, device))
        seed_info.append({"seed": s, **info})
        torch.save(model.state_dict(), MODELS / f"{tag}_seed{s}.pt")
    p_new = pd.Series(np.mean(probs, axis=0), index=df.index, name=label)
    print(f"total time {(time.time() - t1) / 60:.1f} min")

    search.to_csv(RESULTS / f"{tag}_search.csv", index=False)
    (MODELS / f"{tag}_config.json").write_text(json.dumps(
        {"model": args.model, "window": args.window, "config": best_cfg, "features": feats + ["row_present"],
         "seeds": seed_info}, indent=2, default=float))
    pd.DataFrame({label: p_new, TARGET: df[TARGET], "split": df["split"]}).to_parquet(
        PROCESSED / f"{tag}_preds.parquet")

    # ---- 3) validation comparison on the same days ----
    others = {}
    frozen_file = f"{args.model}_w{args.window}" + ("_noaa" if args.noaa else "") + "_preds.parquet"
    if args.suffix and (PROCESSED / frozen_file).exists():
        fz = pd.read_parquet(PROCESSED / frozen_file)
        others[fz.columns[0] + " [frozen]"] = fz[fz.columns[0]]
    for file, col in [("mlp_noaa_preds.parquet", "MLP+NOAA"), ("mlp_preds.parquet", "MLP")]:
        if (PROCESSED / file).exists():
            others[col] = pd.read_parquet(PROCESSED / file)[col]
    base = pd.read_parquet(PROCESSED / "baseline_preds.parquet")
    others["B4_logistic"], others["B2_NOAA"] = base["B4_logistic"], base["B2_NOAA"]
    cols_in = {label: p_new, **others}
    comp = pd.concat([pd.DataFrame(cols_in), df[[TARGET, "split"]]], axis=1, join="inner")
    sub = comp[comp["split"].eq("val")].dropna()
    yv, dates = sub[TARGET].values, sub.index.values
    fc = {k: sub[k].values for k in cols_in}

    metrics = []
    for k, p in fc.items():
        lo, hi = ev.bootstrap(yv, p, dates, n_boot=500)
        metrics.append({"forecast": k, **ev.evaluate(yv, p), "bss_ci_low": lo, "bss_ci_high": hi})
    metrics = pd.DataFrame(metrics)
    pairs = []
    for other in others:
        c = ev.compare(yv, fc[label], fc[other], dates, metric=ev.brier, n_boot=500)
        pairs.append({"vs": other, "brier_diff": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                      "verdict": ("new model better" if c["ci_high"] < 0 else
                                  "new model worse" if c["ci_low"] > 0 else "not significantly different")})
    pairs = pd.DataFrame(pairs)
    metrics.to_csv(RESULTS / f"{tag}_metrics.csv", index=False)
    pairs.to_csv(RESULTS / f"{tag}_vs_others.csv", index=False)
    ev.plot_reliability(fc, yv, FIGS / f"{tag}_reliability_val.png", title=f"{label} vs others (val 2015-2018)")

    pd.set_option("display.width", 170)
    print("\nPer-seed validation Brier:", [round(d["val_brier"], 4) for d in seed_info],
          "| stopped at epochs:", [d["best_epoch"] for d in seed_info])
    print(f"\n=== validation 2015-2018 ({len(sub)} days) ===")
    cols = ["forecast", "brier", "bss", "bss_ci_low", "bss_ci_high", "log_loss", "ece", "auc", "tss",
            "allclear_5pct", "allclear_10pct"]
    print(metrics[cols].round(4).to_string(index=False))
    print(f"\nBrier of {label} minus each other forecast (negative = new model better):")
    print(pairs.round(4).to_string(index=False))
    print(f"\nSaved: results/{tag}_*, results/figures/{tag}_reliability_val.png")


if __name__ == "__main__":
    main()
