"""
Optional step 7 (done before opening the test years): 2D CNN on a map of the solar disk.

Question it answers: does WHERE the sunspot regions are on the disk (near the edge, clustered,
next to each other) add anything beyond the 35 tabular features? The model sees the map AND the
same 35 features as the MLP, so comparing it with the MLP isolates the value of the map.

Map: see src/maps.py (8 channels x 16 latitude rows x 32 longitude columns, one per day, from the
SRS issued on day D, so no look-ahead). Model: see MapCNN in src/models_torch.py (about 20-40 k weights).
Training, search, early stopping and the 5-seed ensemble are identical to the other models.
The model is frozen after this run, whatever it scores, and then joins the test as a SECONDARY model.

Run on the Mac:
    python src/train_map.py --check                  draw example maps and stop (sanity check)
    python src/train_map.py --device mps --quick     time one training
    python src/train_map.py --device mps             full run
Outputs: results/map_cnn_*, results/figures/map_cnn_*, results/figures/map_example_*.png,
         data/processed/map_cnn_preds.parquet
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
from features import (ALL_FEATURES, PROCESSED, ROOT, TARGET, Standardizer,  # noqa: E402
                      load_daily, load_regions, transform)
from maps import CHANNELS, H, W, build_maps, plot_map  # noqa: E402

RESULTS, MODELS, FIGS = ROOT / "results", ROOT / "results" / "models", ROOT / "results" / "figures"
TAG, LABEL = "map_cnn", "2D map CNN"
BASE = {"lr": 1e-3, "wd": 1e-4, "batch": 256}
GRID = [{**BASE, "width": w, "dropout": d} for w in (8, 16) for d in (0.1, 0.3)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true", help="1 config, 1 seed; prints a full-run time estimate")
    ap.add_argument("--check", action="store_true", help="draw example maps and stop")
    ap.add_argument("--sweep", type=int, nargs="+", metavar="WIDTH",
                    help="capacity sweep: train these widths (dropout 0.1, 3 seeds each) and plot val Brier vs size. "
                         "Diagnostic only: writes map_cnn_width_sweep.* and does not touch the frozen model")
    args = ap.parse_args()

    # ---- data: 35 features (as for the MLP) + the map ----
    df_all = load_daily()
    df = df_all[df_all[TARGET].notna()]
    regions = load_regions()
    t0 = time.time()
    maps = build_maps(regions, df.index)
    FIGS.mkdir(parents=True, exist_ok=True)
    print(f"maps {maps.shape} built in {time.time() - t0:.1f} s; "
          f"{(maps[:, CHANNELS.index('count')].sum(axis=(1, 2)) > 0).mean():.1%} of days have regions")

    if args.check:
        # the most active validation day (largest total area) and a typical one, plus what the SRS listed
        val_idx = np.where(df["split"].eq("val").values)[0]
        area = maps[val_idx, 0].sum(axis=(1, 2))
        for kind, i in [("active", val_idx[area.argmax()]), ("typical", val_idx[np.argsort(area)[len(area) // 2]])]:
            d = df.index[i]
            plot_map(maps[i], f"{kind} day {d.date()} (M flare next day: {int(df[TARGET].iloc[i])})",
                     FIGS / f"map_example_{kind}.png")
            listed = regions[regions["issue_date"].eq(d)][["region", "lat", "cmd", "area", "mcintosh", "mag_type"]]
            print(f"\n{kind} day {d.date()}: {len(listed)} regions in the SRS, "
                  f"{int(np.count_nonzero(maps[i, CHANNELS.index('count')]))} painted cells")
            print(listed.to_string(index=False))
        print("\nSaved: results/figures/map_example_active.png, map_example_typical.png")
        return

    import torch
    from models_torch import MapCNN
    from train_torch import pick_device, predict, train_one
    device = pick_device(args.device)
    print(f"PyTorch {torch.__version__} on {device}")

    train, val = df["split"].eq("train"), df["split"].eq("val")
    X_tab = transform(df, ALL_FEATURES)
    sc = Standardizer().fit(X_tab[train])
    X = np.concatenate([maps.reshape(len(df), -1), sc(X_tab).values.astype(np.float32)], axis=1)
    del maps
    Xs = torch.tensor(X, dtype=torch.float32)
    del X
    y = torch.tensor(df[TARGET].values, dtype=torch.float32)
    tr, va = torch.tensor(train.values), torch.tensor(val.values)
    Xtr, ytr, Xva, yva = Xs[tr], y[tr], Xs[va], y[va]
    map_shape = (len(CHANNELS), H, W)

    def build(n_in, cfg):
        return MapCNN(n_in, cfg["width"], cfg["dropout"], map_shape)

    def name(cfg):
        n_w = sum(p.numel() for p in build(Xs.shape[1], cfg).parameters())
        return f"width={cfg['width']} dropout={cfg['dropout']} ({n_w:,} weights)"

    if args.sweep:
        rows, t1 = [], time.time()
        for w in args.sweep:
            cfg = {**BASE, "width": w, "dropout": 0.1}
            n_w = sum(p.numel() for p in build(Xs.shape[1], cfg).parameters())
            scores, epochs = [], []
            for s in (0, 1, 2):
                _, info, _ = train_one(Xtr, ytr, Xva, yva, cfg, s, device, build=build)
                scores.append(info["val_brier"]); epochs.append(info["best_epoch"])
            rows.append({"width": w, "weights": n_w, "val_brier_mean": np.mean(scores), "val_brier_std": np.std(scores),
                         "best_epochs": str(epochs)})
            print(f"  width={w:4d} ({n_w:>9,} weights)  val Brier {np.mean(scores):.4f} +/- {np.std(scores):.4f}  "
                  f"epochs {epochs}   [{(time.time() - t1) / 60:.1f} min so far]")
        sw = pd.DataFrame(rows)
        sw.to_csv(RESULTS / "map_cnn_width_sweep.csv", index=False)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.errorbar(sw["weights"], sw["val_brier_mean"], yerr=sw["val_brier_std"], marker="o", capsize=3,
                    label="2D map CNN (mean of 3 seeds)")
        for _, r in sw.iterrows():
            ax.annotate(f"w={int(r['width'])}", (r["weights"], r["val_brier_mean"]), textcoords="offset points",
                        xytext=(4, 6), fontsize=8)
        for val_b, lab, ls in [(0.0567, "MLP, no map (0.0567)", "--"), (0.0598, "NOAA (0.0598)", ":")]:
            ax.axhline(val_b, color="grey", ls=ls, lw=1, label=lab)
        ax.set_xscale("log"); ax.set_xlabel("number of weights (log scale)"); ax.set_ylabel("validation Brier (lower = better)")
        ax.set_title("Does a bigger 2D CNN help? (val 2015-2018)"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIGS / "map_cnn_width_sweep.png", dpi=150); plt.close(fig)
        print("\nSaved: results/map_cnn_width_sweep.csv, results/figures/map_cnn_width_sweep.png")
        return

    if args.quick:
        t1 = time.time()
        _, info, _ = train_one(Xtr, ytr, Xva, yva, GRID[0], 0, device, build=build)
        per = time.time() - t1
        print(f"\nQuick run ({name(GRID[0])}): val Brier {info['val_brier']:.4f}, "
              f"stopped at epoch {info['best_epoch']} of {info['epochs_run']}, took {per:.0f} s")
        print(f"Estimated full run: 17 trainings x ~{per:.0f} s = about {17 * per / 60:.0f} min on {device}")
        print("(Reference to beat: MLP on the same 35 features 0.0567, logistic 0.0566, NOAA 0.0598)")
        return

    # ---- search, then 5-seed ensemble ----
    rows, t1 = [], time.time()
    for cfg in GRID:
        scores = []
        for s in (0, 1, 2):
            _, info, _ = train_one(Xtr, ytr, Xva, yva, cfg, s, device, build=build)
            scores.append(info["val_brier"])
            rows.append({"config": name(cfg), "seed": s, **info})
        print(f"  {name(cfg):42s} val Brier {np.mean(scores):.4f} +/- {np.std(scores):.4f}   "
              f"[{(time.time() - t1) / 60:.1f} min so far]")
    search = pd.DataFrame(rows)
    best_name = search.groupby("config")["val_brier"].mean().idxmin()
    best_cfg = next(c for c in GRID if name(c) == best_name)
    print(f"best config: {best_name}")

    MODELS.mkdir(parents=True, exist_ok=True)
    probs, seed_info = [], []
    for s in range(5):
        model, info, _ = train_one(Xtr, ytr, Xva, yva, best_cfg, s, device, build=build)
        probs.append(predict(model, Xs, device))
        seed_info.append({"seed": s, **info})
        torch.save(model.state_dict(), MODELS / f"{TAG}_seed{s}.pt")
    p_new = pd.Series(np.mean(probs, axis=0), index=df.index, name=LABEL)
    print(f"total time {(time.time() - t1) / 60:.1f} min")
    search.to_csv(RESULTS / f"{TAG}_search.csv", index=False)
    (MODELS / f"{TAG}_config.json").write_text(json.dumps(
        {"config": best_cfg, "map_channels": CHANNELS, "map_shape": list(map_shape), "features": ALL_FEATURES,
         "seeds": seed_info}, indent=2, default=float))
    pd.DataFrame({LABEL: p_new, TARGET: df[TARGET], "split": df["split"]}).to_parquet(PROCESSED / f"{TAG}_preds.parquet")

    # ---- validation comparison ----
    others = {}
    for file, col in [("mlp_preds.parquet", "MLP"), ("lstm_w27_preds.parquet", "LSTM (W=27)")]:
        if (PROCESSED / file).exists():
            others[col] = pd.read_parquet(PROCESSED / file)[col]
    base = pd.read_parquet(PROCESSED / "baseline_preds.parquet")
    others["B4_logistic"], others["B2_NOAA"] = base["B4_logistic"], base["B2_NOAA"]
    cols_in = {LABEL: p_new, **others}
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
        c = ev.compare(yv, fc[LABEL], fc[other], dates, metric=ev.brier, n_boot=500)
        pairs.append({"vs": other, "brier_diff": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                      "verdict": ("map CNN better" if c["ci_high"] < 0 else "map CNN worse" if c["ci_low"] > 0
                                  else "not significantly different")})
    pairs = pd.DataFrame(pairs)
    metrics.to_csv(RESULTS / f"{TAG}_metrics.csv", index=False)
    pairs.to_csv(RESULTS / f"{TAG}_vs_others.csv", index=False)
    ev.plot_reliability(fc, yv, FIGS / f"{TAG}_reliability_val.png", title=f"{LABEL} vs others (val 2015-2018)")

    pd.set_option("display.width", 170)
    print("\nPer-seed validation Brier:", [round(d["val_brier"], 4) for d in seed_info],
          "| stopped at epochs:", [d["best_epoch"] for d in seed_info])
    print(f"\n=== validation 2015-2018 ({len(sub)} days) ===")
    cols = ["forecast", "brier", "bss", "bss_ci_low", "bss_ci_high", "log_loss", "ece", "auc", "tss",
            "allclear_5pct", "allclear_10pct"]
    print(metrics[cols].round(4).to_string(index=False))
    print(f"\nBrier of {LABEL} minus each other forecast (negative = map CNN better):")
    print(pairs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
