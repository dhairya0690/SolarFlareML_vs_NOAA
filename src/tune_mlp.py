"""
Random search over the MLP's settings, day-1 M-class target (validation 2015-2018 only; test not scored).

Searched (never varied before): learning rate, batch size, number of layers, activation function, input scaler,
plus width, weight decay (what sklearn calls alpha) and dropout. The number of epochs is not a setting: training
runs up to 300 epochs and early stopping keeps the epoch with the best validation Brier.
    learning rate  1e-4 .. 1e-2 (log scale)      batch size  64 / 128 / 256 / 512
    layers 1..4, width 16..256 (each layer half the previous, like the frozen (64, 32))
    activation  relu / tanh / gelu / silu         scaler  standard (ours) / robust (median-IQR) / quantile (to normal)
    weight decay 1e-6 .. 1e-2 (log)               dropout 0 .. 0.5

Protocol, declared before running (so a lucky search can't fool us):
  Stage 1  N random configs + the frozen config, 2 seeds each, scored on validation Brier.
  Stage 2  top 5 configs + the frozen one are re-trained with 10 FRESH seeds (seed 100-109); the ensemble of the
           10 is compared with the frozen config's ensemble (paired month-block bootstrap). Fresh seeds remove
           seed luck; the winner of 150 tries can still be lucky on these 4 validation YEARS, hence stage 3.
  Stage 3  time-shifted check on years the search never scored: train 1997-2010, early-stop on 2015-2018,
           SCORE on 2011-2014. The stage-2 winner and the frozen config are compared there (5 seeds each).
  Rule     the winner is added to the test as an ADDITIONAL secondary row "MLP (tuned)" only if
           (a) stage 2: its Brier is lower than the frozen config's with a 95% CI that excludes zero, AND
           (b) stage 3: its Brier on 2011-2014 is not higher than the frozen config's.
           Otherwise the frozen MLP stays as is. The frozen MLP is never replaced either way.

Run (CPU is fine; about 20-40 min):
    python src/tune_mlp.py                 full (150 configs)
    python src/tune_mlp.py --quick         8 configs, few seeds: smoke test (~2 min)
    python src/tune_mlp.py --n 300         bigger search

Outputs: results/tune_mlp_search.csv, results/tune_mlp_final.csv, results/models/mlp_tuned_config.json,
         results/figures/tune_mlp_landscape.png, data/processed/mlp_tuned_preds.parquet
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
from features import ALL_FEATURES, PROCESSED, ROOT, TARGET, Standardizer, load_daily, transform  # noqa: E402

RESULTS, MODELS, FIGS = ROOT / "results", ROOT / "results" / "models", ROOT / "results" / "figures"
ACTS = ["relu", "tanh", "gelu", "silu"]
SCALERS = ["standard", "robust", "quantile"]
FROZEN = {"lr": 1e-3, "batch": 256, "layers": 2, "width": 64, "act": "relu", "wd": 1e-4, "dropout": 0.1,
          "scaler": "standard"}
MAX_EPOCHS = 300


def hidden(cfg):
    return tuple(max(8, cfg["width"] >> i) for i in range(cfg["layers"]))


def sample(rng):
    return {"lr": float(10 ** rng.uniform(-4, -2)), "batch": int(rng.choice([64, 128, 256, 512])),
            "layers": int(rng.integers(1, 5)), "width": int(rng.choice([16, 32, 64, 128, 256])),
            "act": str(rng.choice(ACTS)), "wd": float(10 ** rng.uniform(-6, -2)),
            "dropout": float(round(rng.uniform(0, 0.5), 2)), "scaler": str(rng.choice(SCALERS))}


def short(cfg):
    return (f"lr={cfg['lr']:.1e} batch={cfg['batch']} hidden={hidden(cfg)} act={cfg['act']} "
            f"wd={cfg['wd']:.1e} dropout={cfg['dropout']} scaler={cfg['scaler']}")


def main() -> None:
    import torch
    from torch import nn
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import QuantileTransformer
    from train_torch import pick_device, predict, train_one

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="number of random configs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random search itself")
    args = ap.parse_args()
    dev = pick_device(args.device)
    n_cfg = 8 if args.quick else args.n
    s2_seeds = list(range(100, 102 if args.quick else 110))
    s3_seeds = list(range(0, 1 if args.quick else 5))
    print(f"PyTorch {torch.__version__} on {dev} | {n_cfg} random configs + frozen | "
          f"stage 2: {len(s2_seeds)} fresh seeds | stage 3: {len(s3_seeds)} seeds")

    class TunableMLP(nn.Module):
        ACT = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU, "silu": nn.SiLU}

        def __init__(self, n_in, cfg):
            super().__init__()
            layers, d = [], n_in
            for h in hidden(cfg):
                layers += [nn.Linear(d, h), self.ACT[cfg["act"]](), nn.Dropout(cfg["dropout"])]
                d = h
            layers.append(nn.Linear(d, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x).squeeze(-1)

    df = load_daily()
    df = df[df[TARGET].notna()]
    year = df.index.year.values
    split = df["split"].values
    y = torch.tensor(df[TARGET].values, dtype=torch.float32)
    dates = df.index.values
    X_raw = transform(df, ALL_FEATURES)

    def prepare(scaler, train_mask):
        tr = X_raw[train_mask]
        med = tr.median()
        if scaler == "standard":
            Z = Standardizer().fit(tr)(X_raw)
        elif scaler == "robust":
            f = tr.fillna(med)
            iqr = (f.quantile(0.75) - f.quantile(0.25)).replace(0, 1.0)
            Z = ((X_raw.fillna(med) - med) / iqr).clip(-10, 10)
        else:
            qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0)
            qt.fit(tr.fillna(med).values)
            Z = pd.DataFrame(qt.transform(X_raw.fillna(med).values), index=X_raw.index, columns=X_raw.columns)
        return torch.tensor(Z.values, dtype=torch.float32)

    # ---- primary split (as for every other model) ----
    m_tr, m_va = split == "train", split == "val"
    tr_t, va_t = torch.tensor(m_tr), torch.tensor(m_va)
    Xp = {s: prepare(s, m_tr) for s in SCALERS}
    yv = y[va_t].numpy()
    dv = dates[m_va]

    def fit(cfg, X, tr, va, seed):
        tcfg = {"lr": cfg["lr"], "wd": cfg["wd"], "batch": cfg["batch"]}
        model, info, _ = train_one(X[tr], y[tr], X[va], y[va], tcfg, seed, dev, max_epochs=MAX_EPOCHS,
                                   build=lambda n, c: TunableMLP(n, cfg))
        return model, info

    lr_ref = LogisticRegression(C=1.0, max_iter=5000).fit(Xp["standard"][tr_t].numpy(), y[tr_t].numpy())
    logistic_val = ev.brier(yv, lr_ref.predict_proba(Xp["standard"][va_t].numpy())[:, 1])
    print(f"reference on validation: logistic {logistic_val:.4f}, NOAA {ev.brier(yv, df.loc[m_va, 'noaa_pM_d1'].values / 100):.4f}")

    # ---------------- stage 1 ----------------
    rng = np.random.default_rng(args.seed)
    cfgs = [dict(FROZEN)] + [sample(rng) for _ in range(n_cfg)]
    rows, t1 = [], time.time()
    for i, cfg in enumerate(cfgs):
        sc, ep, cap = [], [], 0
        for s in (0, 1):
            _, info = fit(cfg, Xp[cfg["scaler"]], tr_t, va_t, s)
            sc.append(info["val_brier"])
            ep.append(info["best_epoch"])
            cap += info["epochs_run"] >= MAX_EPOCHS
        rows.append({"id": i, **cfg, "layers_hidden": str(hidden(cfg)), "val_brier": float(np.mean(sc)),
                     "val_brier_seed0": sc[0], "val_brier_seed1": sc[1], "best_epochs": str(ep), "hit_epoch_cap": int(cap)})
        if i in (0, 9) or (i + 1) % 25 == 0:
            print(f"  [{i + 1:3d}/{len(cfgs)}] best so far {min(r['val_brier'] for r in rows):.4f}   "
                  f"{(time.time() - t1) / 60:.1f} min")
    search = pd.DataFrame(rows)
    search.to_csv(RESULTS / "tune_mlp_search.csv", index=False)
    rand = search.iloc[1:].sort_values("val_brier")
    print(f"\nStage 1 done. Frozen config: {search.loc[0, 'val_brier']:.4f}. Random configs: best {rand['val_brier'].iloc[0]:.4f}, "
          f"median {rand['val_brier'].median():.4f}, worst {rand['val_brier'].iloc[-1]:.4f}; "
          f"{int((rand['val_brier'] <= search.loc[0, 'val_brier']).sum())} of {len(rand)} are at least as good as frozen; "
          f"{int(rand['hit_epoch_cap'].sum())} hit the 300-epoch cap")
    print("Top 5:")
    print(rand.head(5)[["id", "val_brier", "lr", "batch", "layers_hidden", "act", "wd", "dropout", "scaler"]].round(5).to_string(index=False))

    # ---------------- stage 2 ----------------
    finalists = [0] + list(rand.head(5)["id"])
    ens, per_seed = {}, {}
    for i in finalists:
        cfg = cfgs[i]
        probs, bs = [], []
        for s in s2_seeds:
            model, info = fit(cfg, Xp[cfg["scaler"]], tr_t, va_t, s)
            probs.append(predict(model, Xp[cfg["scaler"]], dev))
            bs.append(info["val_brier"])
        ens[i], per_seed[i] = np.mean(probs, axis=0), bs
    rows2 = []
    for i in finalists:
        c = ev.compare(yv, ens[i][m_va], ens[0][m_va], dv, metric=ev.brier, n_boot=1000)
        rows2.append({"id": i, "role": "frozen" if i == 0 else "finalist", "seed_mean_brier": np.mean(per_seed[i]),
                      "seed_std": np.std(per_seed[i]), "ensemble_brier": ev.brier(yv, ens[i][m_va]),
                      "diff_vs_frozen": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                      "verdict": "frozen" if i == 0 else "better" if c["ci_high"] < 0 else "worse" if c["ci_low"] > 0 else "n.s."})
    s2 = pd.DataFrame(rows2)
    print(f"\nStage 2: fresh seeds ({len(s2_seeds)}), ensemble vs frozen (paired, validation 2015-2018)")
    print(s2.round(5).to_string(index=False))
    winner = int(s2[s2["id"] != 0].sort_values("ensemble_brier")["id"].iloc[0])
    w = s2[s2["id"] == winner].iloc[0]
    print(f"\nWinner: id {winner}: {short(cfgs[winner])}")

    # ---------------- stage 3: time-shifted check ----------------
    m_tr2 = (split == "train") & (year <= 2010)
    m_sc = (split == "train") & (year >= 2011)
    tr2, st2 = torch.tensor(m_tr2), torch.tensor(m_sc)
    ys, ds = y[st2].numpy(), dates[m_sc]
    alt = {}
    for name, i in (("frozen", 0), ("winner", winner)):
        cfg = cfgs[i]
        X2 = prepare(cfg["scaler"], m_tr2)
        probs = []
        for s in s3_seeds:
            model, _ = fit(cfg, X2, tr2, va_t, s)          # early stopping on 2015-2018, as in the search
            probs.append(predict(model, X2, dev))
        alt[name] = np.mean(probs, axis=0)
    c3 = ev.compare(ys, alt["winner"][m_sc], alt["frozen"][m_sc], ds, metric=ev.brier, n_boot=1000)
    print(f"\nStage 3: train 1997-2010, early-stop 2015-2018, score 2011-2014 ({int(m_sc.sum())} days, never scored by the search)")
    print(f"  frozen {ev.brier(ys, alt['frozen'][m_sc]):.4f} | winner {ev.brier(ys, alt['winner'][m_sc]):.4f} | "
          f"winner minus frozen {c3['diff']:+.4f} [{c3['ci_low']:+.4f}, {c3['ci_high']:+.4f}]")

    ok_a = bool(w["ci_high"] < 0)
    ok_b = bool(c3["diff"] <= 0)
    adopt = ok_a and ok_b
    print("\n=== RULE ===")
    print(f"(a) stage 2: winner better than frozen with CI excluding 0: {'YES' if ok_a else 'NO'} "
          f"({w['diff_vs_frozen']:+.4f} [{w['ci_low']:+.4f}, {w['ci_high']:+.4f}])")
    print(f"(b) stage 3: winner not worse than frozen on 2011-2014:      {'YES' if ok_b else 'NO'} ({c3['diff']:+.4f})")
    verdict = ("ADD 'MLP (tuned)' to the test as an additional secondary row" if adopt
               else "KEEP the frozen MLP only; tuning did not help")
    print("=> " + verdict)

    MODELS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    s2.to_csv(RESULTS / "tune_mlp_final.csv", index=False)
    (MODELS / "mlp_tuned_config.json").write_text(json.dumps(
        {"winner": cfgs[winner], "winner_id": winner, "adopt": adopt, "stage2": w.to_dict(),
         "stage3_diff": c3, "frozen": FROZEN, "n_random_configs": n_cfg, "search_seed": args.seed,
         "fresh_seeds": s2_seeds}, indent=1, default=float))
    out = pd.DataFrame({"MLP (tuned)": ens[winner], TARGET: df[TARGET].values, "split": split}, index=df.index)
    out.to_parquet(PROCESSED / "mlp_tuned_preds.parquet")        # all days; test rows are NOT looked at

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ylo, yhi = 0.0555, 0.0650
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    fb = search.loc[0, "val_brier"]

    def refs(ax):
        ax.axhline(fb, color="tab:red", ls="--", lw=1, label=f"frozen MLP {fb:.4f}")
        ax.axhline(logistic_val, color="tab:gray", ls=":", lw=1, label=f"logistic {logistic_val:.4f}")
        ax.set_ylim(ylo, yhi)
        ax.set_ylabel("validation Brier (2 seeds)")

    r = search.iloc[1:]
    ax = axs[0, 0]
    ax.plot(np.sort(r["val_brier"].values), ".", ms=4)
    refs(ax)
    ax.set_xlabel("config, sorted by score")
    ax.set_title(f"All {len(r)} random configs ({int((r['val_brier'] > yhi).sum())} above plot range)")
    ax.legend(fontsize=7)
    ax = axs[0, 1]
    ax.scatter(r["lr"], r["val_brier"], s=10)
    ax.set_xscale("log")
    refs(ax)
    ax.set_xlabel("learning rate")
    ax.set_title("learning rate")
    for ax, col, order in ((axs[0, 2], "batch", [64, 128, 256, 512]), (axs[1, 0], "layers", [1, 2, 3, 4]),
                           (axs[1, 1], "act", ACTS), (axs[1, 2], "scaler", SCALERS)):
        for j, v in enumerate(order):
            vals = r.loc[r[col] == v, "val_brier"].values
            ax.scatter(j + np.random.default_rng(1).uniform(-0.15, 0.15, len(vals)), vals, s=10, alpha=0.7)
            if len(vals):
                ax.plot([j - 0.25, j + 0.25], [np.median(vals)] * 2, color="k", lw=2)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([str(o) for o in order])
        refs(ax)
        ax.set_title(f"{col} (black bar = median)")
    fig.suptitle("MLP hyperparameter landscape, day-1 M flare, validation 2015-2018")
    fig.tight_layout()
    fig.savefig(FIGS / "tune_mlp_landscape.png", dpi=150)
    print("\nSaved: results/tune_mlp_search.csv, results/tune_mlp_final.csv, results/models/mlp_tuned_config.json, "
          "results/figures/tune_mlp_landscape.png, data/processed/mlp_tuned_preds.parquet")


if __name__ == "__main__":
    main()
