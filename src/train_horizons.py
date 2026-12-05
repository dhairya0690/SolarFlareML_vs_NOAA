"""
Extension experiments (validation 2015-2018 only; the test years are NOT scored here).

Questions
  1. Lead time and flare class: does ML's edge over NOAA hold for C / M / X flares at day 1, 2 and 3?
  2. Geomagnetic storms (Ap >= 30 on D+k): can the same pipeline forecast storms, and vs NOAA?
  3. Model type: do 1D CNN, LSTM, 2D map CNN, TensorFlow LSTM and MLP+NOAA differ anywhere?
  4. Tuning (--tune): does re-tuning each model for each task change anything?

Two runs, declared before any results are seen:
  * MAIN (default): every model uses the settings COPIED from the frozen day-1 models. Nothing is
    tuned for the new tasks. These are the versions that will be scored on the test years.
  * TUNED (--tune): the same hyperparameter search as day 1 is repeated for every task
    (MLP, 1D CNN, LSTM, map CNN). Reported as a sensitivity check next to MAIN, also scored on test
    as secondary, never swapped in for MAIN.

Tasks (label: event on day D+k; all features known by 22:00 UTC on day D):
    C_d1..3  >= C1 flare     no NOAA forecast: compared with climatology / persistence
    M_d1..3  >= M1 flare     vs NOAA M probability for D+k  (M_d1 repeats the main result = pipeline check)
    X_d1..3  >= X1 flare     vs NOAA X probability for D+k  (few X days in 2015-2018)
    G_d1..3  Ap >= 30 storm  vs NOAA mid-latitude P(minor or major storm), and NOAA's predicted Ap
                             (turned into a probability by a 1-input logistic fit on train);
                             storm tasks get 9 extra Ap features (see build_extras.py)

Run (needs data/processed/extras.parquet: python src/build_extras.py first):
    python src/train_horizons.py --quick                 2-task smoke test, 1 seed, ~2 min
    python src/train_horizons.py --device mps            MAIN, all 12 tasks, all models (~1-1.5 h)
    python src/train_horizons.py --device mps --tune     TUNED (~2.5-3 h; run after MAIN)
Options: --tasks M_d2 G_d1 ...   --models logistic mlp mlp_noaa cnn lstm map tf

Outputs (MAIN / TUNED):
    results/horizon_metrics.csv / horizon_tuned_metrics.csv
    results/horizon_pairs.csv   / horizon_tuned_pairs.csv     paired Brier differences
    results/figures/horizon_bss.png                            skill vs lead time, 4 panels
    data/processed/horizon_<task>_preds.parquet / horizon_tuned_<task>_preds.parquet
    results/models/horizon[_tuned]_<task>_<model>_seed*.pt|.keras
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
from features import (ALL_FEATURES, PROCESSED, ROOT, Standardizer, load_daily, load_regions,  # noqa: E402
                      transform)

RESULTS, MODELS, FIGS = ROOT / "results", ROOT / "results" / "models", ROOT / "results" / "figures"
C1, M1, X1 = 1e-6, 1e-5, 1e-4
W = 27
GEO_FEATURES = ["ap_est", "ap_obs_m1", "ap_max_3d", "ap_max_7d", "ap_mean_27d", "ap_lag24", "ap_lag25", "ap_lag26"]

# task -> (kind, lead, NOAA column or None, "event today" rule for persistence/climatology)
TASKS = {}
for cls, thr, today in [("C", C1, "nC_1d"), ("M", M1, "nM_1d"), ("X", X1, "nX_1d")]:
    for k in (1, 2, 3):
        noaa = None if cls == "C" else (f"noaa_p{cls}_d{k}")
        TASKS[f"{cls}_d{k}"] = ("flare", thr, k, noaa, today)
for k in (1, 2, 3):
    TASKS[f"G_d{k}"] = ("storm", None, k, f"noaa_pstorm_d{k}", "ap_est")

BASE = {"lr": 1e-3, "wd": 1e-4, "batch": 256}
FROZEN = {                      # copied from results/models/*_config.json of the day-1 models
    "mlp": {**BASE, "hidden": (64, 32), "dropout": 0.1},
    "mlp_noaa": {**BASE, "hidden": (32,), "dropout": 0.1},
    "cnn": {**BASE, "channels": 32, "dropout": 0.1},
    "lstm": {**BASE, "hidden": 64, "dropout": 0.3},
    "map": {**BASE, "width": 8, "dropout": 0.1},
}
GRIDS = {                       # the same search grids used for day 1
    "mlp": [{**BASE, "hidden": h, "dropout": d} for h in [(32,), (64, 32), (128, 64)] for d in (0.1, 0.3)],
    "cnn": [{**BASE, "channels": c, "dropout": d} for c in (16, 32) for d in (0.1, 0.3)],
    "lstm": [{**BASE, "hidden": h, "dropout": d} for h in (32, 64) for d in (0.1, 0.3)],
    "map": [{**BASE, "width": w, "dropout": d} for w in (8, 16) for d in (0.1, 0.3)],
}
LABELS = {"logistic": "Logistic", "mlp": "MLP", "mlp_noaa": "MLP+NOAA", "cnn": "1D CNN", "lstm": "LSTM",
          "map": "2D map CNN", "tf": "TF LSTM"}
ALL_MODELS = list(LABELS)


def logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p))


def load_all() -> pd.DataFrame:
    df = load_daily()
    ex_path = PROCESSED / "extras.parquet"
    if not ex_path.exists():
        sys.exit("data/processed/extras.parquet not found: run  python src/build_extras.py  first")
    ex = pd.read_parquet(ex_path)
    ex.index = pd.to_datetime(ex.index)
    df = df.join(ex, how="left")
    for f in GEO_FEATURES:               # Ap is heavy-tailed: log1p, as for the flare counts
        df[f] = np.log1p(df[f].clip(lower=0))
    return df


def make_label(df, kind, thr, k):
    if kind == "storm":
        return df[f"y_G_d{k}"]
    mx = df[f"maxflux_d{k}"]
    return pd.Series(np.where(mx.isna(), np.nan, (mx >= thr).astype(float)), index=df.index)


def main() -> None:
    import torch
    from sklearn.linear_model import LogisticRegression
    from maps import CHANNELS, H, W as MAP_W, build_maps
    from models_torch import CNN1D, MLP, RNN, MapCNN
    from train_seq import make_windows
    from train_torch import pick_device, predict, train_one

    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--device", default="auto", help="for CNN / LSTM / map CNN (mps on the Mac); MLP runs on CPU")
    ap.add_argument("--tune", action="store_true", help="re-run the day-1 search for every task (sensitivity check)")
    ap.add_argument("--quick", action="store_true", help="smoke test: tasks M_d1 G_d1, 1 seed, no TF")
    args = ap.parse_args()
    if args.quick:
        args.tasks = [t for t in args.tasks if t in ("M_d1", "G_d1")] or ["M_d1", "G_d1"]
        args.models = [m for m in args.models if m != "tf"]
    if args.tune:
        args.models = [m for m in args.models if m in GRIDS] + ["logistic"]
    seeds = [0] if args.quick else list(range(5))
    pre = "horizon_tuned" if args.tune else "horizon"
    dev, cpu = pick_device(args.device), torch.device("cpu")
    print(f"PyTorch {torch.__version__} | {'TUNED' if args.tune else 'MAIN (frozen day-1 settings)'} | "
          f"device {dev} | tasks {' '.join(args.tasks)} | models {' '.join(args.models)}")
    MODELS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    df_all = load_all()
    is_tr = df_all["split"].eq("train")
    feat_sets = {"flare": list(ALL_FEATURES), "storm": list(ALL_FEATURES) + GEO_FEATURES}
    scalers = {k: Standardizer().fit(transform(df_all[is_tr], f)) for k, f in feat_sets.items()}
    maps_all = None
    if "map" in args.models:
        t0 = time.time()
        maps_all = build_maps(load_regions(), df_all.index).reshape(len(df_all), -1)
        print(f"maps built in {time.time() - t0:.0f} s")
    tf_mod = None
    if "tf" in args.models:
        import tensorflow as tf_mod  # noqa: F401
        print(f"TensorFlow {tf_mod.__version__} (CPU)")

    def fit_ensemble(name, Xt, yt, tr, va, cfg, build, device, tag):
        probs, eps = [], []
        for s in seeds:
            m, info, _ = train_one(Xt[tr], yt[tr], Xt[va], yt[va], cfg, s, device, build=build)
            probs.append(predict(m, Xt, device))
            eps.append(info["best_epoch"])
            torch.save(m.state_dict(), MODELS / f"{tag}_seed{s}.pt")
        return np.mean(probs, axis=0), eps

    def search(Xt, yt, tr, va, grid, build, device):
        scores = []
        for cfg in grid:
            sc = [train_one(Xt[tr], yt[tr], Xt[va], yt[va], cfg, s, device, build=build)[1]["val_brier"]
                  for s in (0, 1, 2)]
            scores.append(np.mean(sc))
        return grid[int(np.argmin(scores))], scores

    def train_tf(Xw, y, tr, va, cfg, tag):
        keras = tf_mod.keras
        Xtr, ytr, Xva, yva = Xw[tr], y[tr], Xw[va], y[va]
        sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))  # noqa: E731

        class Stop(keras.callbacks.Callback):
            def __init__(self):
                super().__init__()
                self.best, self.wait, self.best_w, self.best_ep = np.inf, 0, None, 0

            def on_epoch_end(self, epoch, logs=None):
                b = ev.brier(yva, sig(self.model.predict(Xva, batch_size=4096, verbose=0).ravel()))
                if b < self.best - 1e-6:
                    self.best, self.wait, self.best_w, self.best_ep = b, 0, self.model.get_weights(), epoch
                else:
                    self.wait += 1
                    if self.wait >= 25:
                        self.model.stop_training = True
        probs, eps = [], []
        for s in seeds:
            keras.utils.set_random_seed(s)
            m = keras.Sequential([keras.Input(shape=Xw.shape[1:]), keras.layers.LSTM(cfg["hidden"]),
                                  keras.layers.Dropout(cfg["dropout"]), keras.layers.Dense(1)])
            m.compile(optimizer=keras.optimizers.AdamW(learning_rate=cfg["lr"], weight_decay=cfg["wd"]),
                      loss=keras.losses.BinaryCrossentropy(from_logits=True))
            cb = Stop()
            m.fit(Xtr, ytr, batch_size=cfg["batch"], epochs=300, shuffle=True, callbacks=[cb], verbose=0)
            m.set_weights(cb.best_w)
            probs.append(sig(m.predict(Xw, batch_size=4096, verbose=0).ravel()))
            eps.append(cb.best_ep)
            m.save(MODELS / f"{tag}_seed{s}.keras")
        return np.mean(probs, axis=0), eps

    metrics, pairs, chosen, t_start = [], [], {}, time.time()
    for task in args.tasks:
        kind, thr, k, noaa_col, today = TASKS[task]
        t0 = time.time()
        feats = feat_sets[kind]
        sc = scalers[kind]
        y_all = make_label(df_all, kind, thr, k)
        df = df_all[y_all.notna()]
        y_np = y_all[df.index].values.astype(np.float32)
        train, val = df["split"].eq("train").values, df["split"].eq("val").values
        print(f"\n=== {task} | train {train.sum()} days ({y_np[train].mean():.1%} event) | "
              f"val {val.sum()} days ({y_np[val].mean():.1%}, {int(y_np[val].sum())} events)")
        preds = {}

        # ---- reference forecasts ----
        had = (df[today] > (np.log1p(29) if kind == "storm" else 0))   # ap_est is log1p-scaled
        preds["Climatology"] = had.astype(float).rolling(81, min_periods=27).mean()
        p1, p0 = y_np[train & had.values].mean(), y_np[train & ~had.values].mean()
        preds["Persistence"] = pd.Series(np.where(had, p1, p0), index=df.index)
        if noaa_col:
            preds["NOAA"] = df[noaa_col] / (1.0 if kind == "storm" else 100.0)
        if kind == "storm":
            rec = df[f"ap_lag{27 - k}"] > np.log1p(29)                     # storm one rotation earlier
            ok = df[f"ap_lag{27 - k}"].notna().values
            r1 = y_np[train & ok & rec.values].mean()
            r0 = y_np[train & ok & ~rec.values].mean()
            preds["Recurrence (27 d)"] = pd.Series(np.where(ok, np.where(rec, r1, r0), np.nan), index=df.index)
            apx = np.log1p(df[[f"noaa_ap_pred_d{k}"]].clip(lower=0))
            okp = apx.notna().values.ravel()
            lr1 = LogisticRegression(max_iter=1000).fit(apx.values[train & okp], y_np[train & okp])
            pa = np.full(len(df), np.nan)
            pa[okp] = lr1.predict_proba(apx.values[okp])[:, 1]
            preds["NOAA Ap (calibrated)"] = pd.Series(pa, index=df.index)

        Xf_df = sc(transform(df, feats))
        Xf = Xf_df.values.astype(np.float32)
        yt = torch.tensor(y_np)
        tr, va = torch.tensor(train), torch.tensor(val)

        if "logistic" in args.models:
            lr = LogisticRegression(C=1.0, max_iter=5000).fit(Xf[train], y_np[train])
            preds["Logistic"] = pd.Series(lr.predict_proba(Xf)[:, 1], index=df.index)

        def run(mname, X, build, device, label):
            cfg = FROZEN[mname]
            if args.tune and mname in GRIDS:
                cfg, scores = search(X, yt, tr, va, GRIDS[mname], build, device)
                chosen[(task, mname)] = {kk: vv for kk, vv in cfg.items() if kk not in BASE}
            p, eps = fit_ensemble(mname, X, yt, tr, va, cfg, build, device, f"{pre}_{task}_{mname}")
            preds[label] = pd.Series(p, index=df.index)
            extra = f" chose {chosen[(task, mname)]}" if (task, mname) in chosen else ""
            print(f"  {label:12s} best epochs {eps}{extra}   [{(time.time() - t0) / 60:.1f} min]")

        if "mlp" in args.models:
            run("mlp", torch.tensor(Xf), lambda n, c: MLP(n, c["hidden"], c["dropout"]), cpu, "MLP")
        if "mlp_noaa" in args.models and noaa_col and not args.tune:
            nl = logit(preds["NOAA"].fillna(preds["NOAA"][train].median()).values)
            nl = (nl - nl[train].mean()) / nl[train].std()
            Xn = torch.tensor(np.column_stack([Xf, nl]).astype(np.float32))
            run("mlp_noaa", Xn, lambda n, c: MLP(n, c["hidden"], c["dropout"]), cpu, "MLP+NOAA")
        Xw = None
        if any(m in args.models for m in ("cnn", "lstm", "tf")):
            Xw_np = make_windows(df_all, feats, sc, df.index, W)
            Xw = torch.tensor(Xw_np)
        if "cnn" in args.models:
            run("cnn", Xw, lambda n, c: CNN1D(n, c["channels"], c["dropout"]), dev, "1D CNN")
        if "lstm" in args.models:
            run("lstm", Xw, lambda n, c: RNN(n, c["hidden"], c["dropout"], cell="lstm"), dev, "LSTM")
        if "map" in args.models:
            pos = df_all.index.get_indexer(df.index)
            Xm = torch.tensor(np.concatenate([maps_all[pos], Xf], axis=1))
            shape = (len(CHANNELS), H, MAP_W)
            run("map", Xm, lambda n, c: MapCNN(n, c["width"], c["dropout"], shape), dev, "2D map CNN")
            del Xm
        if "tf" in args.models and not args.tune:
            p, eps = train_tf(Xw_np, y_np, train, val, FROZEN["lstm"], f"{pre}_{task}_tf")
            preds["TF LSTM"] = pd.Series(p, index=df.index)
            print(f"  {'TF LSTM':12s} best epochs {eps}   [{(time.time() - t0) / 60:.1f} min]")

        out = pd.DataFrame(preds)
        out["y"], out["split"] = y_all[df.index], df["split"]
        out.to_parquet(PROCESSED / f"{pre}_{task}_preds.parquet")
        if args.tune and (PROCESSED / f"horizon_{task}_preds.parquet").exists():   # bring in MAIN for comparison
            main_p = pd.read_parquet(PROCESSED / f"horizon_{task}_preds.parquet")
            for c in ("MLP", "1D CNN", "LSTM", "2D map CNN"):
                if c in main_p and c in out:
                    out[c + " [main]"] = main_p[c]

        # ---- validation scores, same days for every forecast ----
        sub = out[out["split"].eq("val")].dropna()
        yv, dates = sub["y"].values, sub.index.values
        fc = [c for c in out.columns if c not in ("y", "split")]
        for c in fc:
            lo, hi = ev.bootstrap(yv, sub[c].values, dates, n_boot=500)
            metrics.append({"task": task, "forecast": c, **ev.evaluate(yv, sub[c].values),
                            "bss_ci_low": lo, "bss_ci_high": hi})
        refs = [r for r in ("NOAA", "NOAA Ap (calibrated)", "Logistic", "Climatology") if r in fc]
        model_cols = [c for c in fc if c in LABELS.values()]
        for c in model_cols:
            for r in refs + ([c + " [main]"] if c + " [main]" in fc else []):
                if r == c:
                    continue
                d = ev.compare(yv, sub[c].values, sub[r].values, dates, metric=ev.brier, n_boot=500)
                pairs.append({"task": task, "model": c, "vs": r, "brier_diff": d["diff"], "ci_low": d["ci_low"],
                              "ci_high": d["ci_high"], "verdict": "better" if d["ci_high"] < 0 else
                              "worse" if d["ci_low"] > 0 else "n.s."})
        print(f"  done in {(time.time() - t0) / 60:.1f} min, val days scored: {len(sub)}")

    metrics, pairs = pd.DataFrame(metrics), pd.DataFrame(pairs)
    mpath = RESULTS / (f"{pre}_metrics.csv")
    ppath = RESULTS / (f"{pre}_pairs.csv")
    if not args.quick:
        metrics.to_csv(mpath, index=False)
        pairs.to_csv(ppath, index=False)
        if chosen:
            (RESULTS / "horizon_tuned_choices.json").write_text(json.dumps(
                {f"{t}/{m}": c for (t, m), c in chosen.items()}, indent=1, default=str))

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    print(f"\n=== validation 2015-2018 | total {(time.time() - t_start) / 60:.1f} min ===")
    wide = metrics.pivot_table(index="forecast", columns="task", values="bss", sort=False)
    print("\nBrier skill score (higher = better; NaN = not available for that task):")
    print(wide[[t for t in args.tasks if t in wide.columns]].round(3).to_string())
    print("\nAUC:")
    print(metrics.pivot_table(index="forecast", columns="task", values="auc", sort=False)
          [[t for t in args.tasks if t in wide.columns]].round(3).to_string())
    print("\nAll-clear fraction at 5% miss:")
    print(metrics.pivot_table(index="forecast", columns="task", values="allclear_5pct", sort=False)
          [[t for t in args.tasks if t in wide.columns]].round(2).to_string())
    print("\nEvent days in val:", {t: int(metrics[(metrics.task == t)]["base_rate"].iloc[0] *
                                       metrics[(metrics.task == t)]["n"].iloc[0]) for t in args.tasks})
    show = pairs[pairs["vs"].isin(["NOAA", "NOAA Ap (calibrated)"]) | pairs["vs"].str.endswith("[main]")]
    print("\nBrier difference (model minus reference; negative = model better):")
    print(show.round(4).to_string(index=False))
    if "M_d1" in args.tasks and not args.tune:
        print("\nPipeline check M_d1 vs frozen files: logistic 0.0566, MLP 0.0567, MLP+NOAA 0.0561, 1D CNN 0.0569, "
              "LSTM 0.0556, map CNN 0.0569, TF 0.0567, NOAA 0.0598")
        print(metrics[metrics.task.eq("M_d1")][["forecast", "brier"]].round(4).to_string(index=False))

    # ---- figure: skill vs lead time per class ----
    if not args.quick and not args.tune:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharey=False)
        show_fc = ["NOAA", "Climatology", "Persistence", "Logistic", "MLP", "LSTM", "2D map CNN"]
        sty = {"NOAA": ("k", ":"), "Climatology": ("tab:green", "-."), "Persistence": ("tab:red", "-."),
               "Logistic": ("tab:gray", "--"), "MLP": ("tab:orange", "-"), "LSTM": ("tab:blue", "-"),
               "2D map CNN": ("tab:purple", "-")}
        for ax, (cls, title) in zip(axs, [("C", ">= C flare"), ("M", ">= M flare"), ("X", ">= X flare"),
                                          ("G", "storm (Ap >= 30)")]):
            ts = [f"{cls}_d{k}" for k in (1, 2, 3) if f"{cls}_d{k}" in args.tasks]
            if not ts:
                continue
            for i, f in enumerate(show_fc):
                r = metrics[metrics.forecast.eq(f) & metrics.task.isin(ts)].set_index("task").reindex(ts)
                if r["bss"].isna().all():
                    continue
                x = np.array([int(t[-1]) for t in ts]) + (i - 3) * 0.04
                c, ls = sty[f]
                ax.errorbar(x, r["bss"], yerr=[r["bss"] - r["bss_ci_low"], r["bss_ci_high"] - r["bss"]],
                            color=c, ls=ls, marker="o", ms=4, capsize=2, label=f)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels(["day 1", "day 2", "day 3"])
            ax.set_title(title)
        axs[0].set_ylabel("Brier skill score (95% CI)")
        axs[-1].legend(fontsize=7)
        fig.suptitle("Skill vs lead time, validation 2015-2018 (models with frozen day-1 settings)")
        fig.tight_layout()
        fig.savefig(FIGS / "horizon_bss.png", dpi=150)
        print("\nSaved figure: results/figures/horizon_bss.png")
    if not args.quick:
        print(f"Saved: {mpath.relative_to(ROOT)}, {ppath.relative_to(ROOT)}, data/processed/{pre}_*_preds.parquet")


if __name__ == "__main__":
    main()
