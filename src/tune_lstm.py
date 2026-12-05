"""
Random search over the LSTM's settings, day-1 M-class target, window W=27 (validation 2015-2018 only; test not scored).

Searched (only hidden size {32, 64} and dropout {0.1, 0.3} were tried before; window length was swept separately,
and was flat from 14 to 54 days, so it stays at 27):
    cell            LSTM / GRU                     (GRU = simpler memory cell, fewer weights)
    hidden size     16 / 32 / 64 / 128 / 256
    layers          1 / 2 / 3                      (stacked recurrent layers; dropout also between layers)
    direction       forward only / bidirectional   (both read ONLY the past 27 days: no look-ahead)
    readout         last step / mean over the 27 steps
    dropout         0 .. 0.5
    learning rate   1e-4 .. 1e-2 (log)             batch size   64 / 128 / 256 / 512
    weight decay    1e-6 .. 1e-2 (log)
Epochs are not a setting: up to 300 epochs, early stopping on validation Brier (patience 25), as for every model.
Device: MPS, the same device as the frozen LSTM (CPU vs MPS alone moves Brier by ~0.0005-0.001).

Protocol, declared before running (identical to tune_mlp.py):
  Stage 1  N random configs + the frozen config, 2 seeds each, scored on validation Brier.
  Stage 2  top 5 + frozen re-trained with 10 FRESH seeds (100-109); 10-seed ensemble vs frozen ensemble
           (paired month-block bootstrap).
  Stage 3  time-shifted check: train 1997-2010, early-stop on 2015-2018, SCORE on 2011-2014; winner vs frozen,
           5 seeds each.
  Rule     add "LSTM (tuned)" to the test as an ADDITIONAL secondary row only if
           (a) stage 2: winner's Brier lower than frozen with a 95% CI excluding zero, AND
           (b) stage 3: winner's Brier on 2011-2014 not higher than frozen's.
           The PRIMARY comparison stays the frozen LSTM vs NOAA whatever happens here.

Run:
    python src/tune_lstm.py --quick        4 configs, few seeds: smoke test + time estimate for the full run
    python src/tune_lstm.py                full (60 configs)

Outputs: results/tune_lstm_search.csv, results/tune_lstm_final.csv, results/models/lstm_tuned_config.json,
         results/figures/tune_lstm_landscape.png, data/processed/lstm_tuned_preds.parquet
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from features import ALL_FEATURES, PROCESSED, ROOT, TARGET, Standardizer, load_daily, transform  # noqa: E402
from train_seq import make_windows  # noqa: E402

RESULTS, MODELS, FIGS = ROOT / "results", ROOT / "results" / "models", ROOT / "results" / "figures"
W = 27
MAX_EPOCHS = 300
FROZEN = {"cell": "lstm", "hidden": 64, "layers": 1, "bidir": False, "readout": "last", "dropout": 0.3,
          "lr": 1e-3, "batch": 256, "wd": 1e-4}


def sample(rng):
    return {"cell": str(rng.choice(["lstm", "gru"])), "hidden": int(rng.choice([16, 32, 64, 128, 256])),
            "layers": int(rng.integers(1, 4)), "bidir": bool(rng.random() < 0.5),
            "readout": str(rng.choice(["last", "mean"])), "dropout": float(round(rng.uniform(0, 0.5), 2)),
            "lr": float(10 ** rng.uniform(-4, -2)), "batch": int(rng.choice([64, 128, 256, 512])),
            "wd": float(10 ** rng.uniform(-6, -2))}


def short(c):
    return (f"{c['cell']} hidden={c['hidden']} layers={c['layers']} {'bidir' if c['bidir'] else 'forward'} "
            f"readout={c['readout']} dropout={c['dropout']} lr={c['lr']:.1e} batch={c['batch']} wd={c['wd']:.1e}")


def main() -> None:
    import torch
    from torch import nn
    from models_torch import RNN
    from train_torch import pick_device, predict, train_one

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="number of random configs")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random search itself")
    args = ap.parse_args()
    dev = pick_device(args.device)
    n_cfg = 4 if args.quick else args.n
    s2_seeds = list(range(100, 102 if args.quick else 110))
    s3_seeds = list(range(0, 1 if args.quick else 5))
    print(f"PyTorch {torch.__version__} on {dev} | W={W} | {n_cfg} random configs + frozen | "
          f"stage 2: {len(s2_seeds)} fresh seeds | stage 3: {len(s3_seeds)} seeds")

    class TunableRNN(nn.Module):
        def __init__(self, n_in, c):
            super().__init__()
            layer = nn.LSTM if c["cell"] == "lstm" else nn.GRU
            self.rnn = layer(n_in, c["hidden"], num_layers=c["layers"], batch_first=True, bidirectional=c["bidir"],
                             dropout=c["dropout"] if c["layers"] > 1 else 0.0)
            self.head = nn.Sequential(nn.Dropout(c["dropout"]), nn.Linear(c["hidden"] * (2 if c["bidir"] else 1), 1))
            self.readout = c["readout"]

        def forward(self, x):
            out, _ = self.rnn(x)
            z = out[:, -1] if self.readout == "last" else out.mean(dim=1)
            return self.head(z).squeeze(-1)

    def build_for(c):
        if c["cell"] == "lstm" and c["layers"] == 1 and not c["bidir"] and c["readout"] == "last":
            return lambda n, _: RNN(n, c["hidden"], c["dropout"], cell="lstm")   # exactly the frozen model class
        return lambda n, _: TunableRNN(n, c)

    # ---- data, built exactly as train_seq.py builds it ----
    df_all = load_daily().copy()
    feats = list(ALL_FEATURES)
    df = df_all[df_all[TARGET].notna()]
    split, year, dates = df["split"].values, df.index.year.values, df.index.values
    y = torch.tensor(df[TARGET].values, dtype=torch.float32)

    def windows(train_mask_all):
        sc = Standardizer().fit(transform(df_all[train_mask_all], feats))
        return torch.tensor(make_windows(df_all, feats, sc, df.index, W))

    t0 = time.time()
    X = windows(df_all["split"].eq("train").values)
    m_tr, m_va = split == "train", split == "val"
    tr_t, va_t = torch.tensor(m_tr), torch.tensor(m_va)
    yv, dv = y[va_t].numpy(), dates[m_va]
    print(f"windows {tuple(X.shape)} built in {time.time() - t0:.1f} s")

    def free():
        # MPS keeps freed memory cached; with many differently sized networks the cache grows until it runs out
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()

    def fit(c, Xw, tr, va, seed):
        tcfg = {"lr": c["lr"], "wd": c["wd"], "batch": c["batch"]}
        model, info, _ = train_one(Xw[tr], y[tr], Xw[va], y[va], tcfg, seed, dev, max_epochs=MAX_EPOCHS,
                                   build=build_for(c))
        return model, info

    def fit_predict(c, Xw, tr, va, seed):
        model, info = fit(c, Xw, tr, va, seed)
        p = predict(model, Xw, dev, bs=1024)
        del model
        free()
        return p, info

    noaa_val = ev.brier(yv, df.loc[m_va, "noaa_pM_d1"].values / 100)
    print(f"references on validation: frozen LSTM 5-seed ensemble 0.0556, logistic 0.0566, NOAA {noaa_val:.4f}")

    # ---------------- stage 1 ----------------
    rng = np.random.default_rng(args.seed)
    cfgs = [dict(FROZEN)] + [sample(rng) for _ in range(n_cfg)]
    rows, t1 = [], time.time()
    for i, c in enumerate(cfgs):
        sc_, ep, cap = [], [], 0
        for s in (0, 1):
            model, info = fit(c, X, tr_t, va_t, s)
            del model
            free()
            sc_.append(info["val_brier"]); ep.append(info["best_epoch"]); cap += info["epochs_run"] >= MAX_EPOCHS
        rows.append({"id": i, **c, "val_brier": float(np.mean(sc_)), "val_brier_seed0": sc_[0],
                     "val_brier_seed1": sc_[1], "best_epochs": str(ep), "hit_epoch_cap": int(cap)})
        el = (time.time() - t1) / 60
        if args.quick or i in (0, 4) or (i + 1) % 10 == 0:
            print(f"  [{i + 1:3d}/{len(cfgs)}] best so far {min(r['val_brier'] for r in rows):.4f}   {el:.1f} min "
                  f"(about {el / (i + 1) * (len(cfgs) - i - 1):.0f} min left in stage 1)")
    search = pd.DataFrame(rows)
    search.to_csv(RESULTS / "tune_lstm_search.csv", index=False)
    rand = search.iloc[1:].sort_values("val_brier")
    fb = search.loc[0, "val_brier"]
    print(f"\nStage 1 done in {(time.time() - t1) / 60:.1f} min. Frozen config: {fb:.4f} (2-seed mean). "
          f"Random: best {rand['val_brier'].iloc[0]:.4f}, median {rand['val_brier'].median():.4f}, "
          f"worst {rand['val_brier'].iloc[-1]:.4f}; {int((rand['val_brier'] <= fb).sum())} of {len(rand)} at least "
          f"as good as frozen; {int(rand['hit_epoch_cap'].sum())} hit the 300-epoch cap")
    print("Top 5:")
    print(rand.head(5)[["id", "val_brier", "cell", "hidden", "layers", "bidir", "readout", "dropout", "lr", "batch",
                        "wd"]].round(5).to_string(index=False))
    if args.quick:
        per = (time.time() - t1) / (2 * len(cfgs))
        full = (2 * 61 + 6 * 10 + 2 * 5) * per / 60
        print(f"\nQUICK: ~{per:.0f} s per training -> full run (60 configs) roughly {full:.0f} min "
              f"(wide variation: big/bidirectional/small-lr configs are slower)")

    # ---------------- stage 2 ----------------
    finalists = [0] + list(rand.head(min(5, len(rand)))["id"])
    ens, per_seed = {}, {}
    t2 = time.time()
    for i in finalists:
        probs, bs = [], []
        for s in s2_seeds:
            p, info = fit_predict(cfgs[i], X, tr_t, va_t, s)
            probs.append(p); bs.append(info["val_brier"])
        ens[i], per_seed[i] = np.mean(probs, axis=0), bs
    rows2 = []
    for i in finalists:
        c2 = ev.compare(yv, ens[i][m_va], ens[0][m_va], dv, metric=ev.brier, n_boot=1000)
        rows2.append({"id": i, "role": "frozen" if i == 0 else "finalist", "seed_mean_brier": np.mean(per_seed[i]),
                      "seed_std": np.std(per_seed[i]), "ensemble_brier": ev.brier(yv, ens[i][m_va]),
                      "diff_vs_frozen": c2["diff"], "ci_low": c2["ci_low"], "ci_high": c2["ci_high"],
                      "verdict": "frozen" if i == 0 else "better" if c2["ci_high"] < 0 else
                      "worse" if c2["ci_low"] > 0 else "n.s."})
    s2 = pd.DataFrame(rows2)
    print(f"\nStage 2 ({(time.time() - t2) / 60:.1f} min): {len(s2_seeds)} fresh seeds, ensemble vs frozen "
          f"(paired, validation 2015-2018)")
    print(s2.round(5).to_string(index=False))
    winner = int(s2[s2["id"] != 0].sort_values("ensemble_brier")["id"].iloc[0])
    w = s2[s2["id"] == winner].iloc[0]
    print(f"\nWinner: id {winner}: {short(cfgs[winner])}")

    # ---------------- stage 3: time-shifted check ----------------
    m_tr2 = (split == "train") & (year <= 2010)
    m_sc = (split == "train") & (year >= 2011)
    X2 = windows((df_all["split"].eq("train") & (df_all.index.year <= 2010)).values)
    tr2 = torch.tensor(m_tr2)
    ys, ds = y[torch.tensor(m_sc)].numpy(), dates[m_sc]
    alt = {}
    for name, i in (("frozen", 0), ("winner", winner)):
        probs = []
        for s in s3_seeds:
            p, _ = fit_predict(cfgs[i], X2, tr2, va_t, s)   # early stopping on 2015-2018, as in the search
            probs.append(p)
        alt[name] = np.mean(probs, axis=0)
    c3 = ev.compare(ys, alt["winner"][m_sc], alt["frozen"][m_sc], ds, metric=ev.brier, n_boot=1000)
    print(f"\nStage 3: train 1997-2010, early-stop 2015-2018, score 2011-2014 ({int(m_sc.sum())} days, never scored "
          f"by the search)")
    print(f"  frozen {ev.brier(ys, alt['frozen'][m_sc]):.4f} | winner {ev.brier(ys, alt['winner'][m_sc]):.4f} | "
          f"winner minus frozen {c3['diff']:+.4f} [{c3['ci_low']:+.4f}, {c3['ci_high']:+.4f}]")

    ok_a, ok_b = bool(w["ci_high"] < 0), bool(c3["diff"] <= 0)
    adopt = ok_a and ok_b
    print("\n=== RULE ===")
    print(f"(a) stage 2: winner better than frozen with CI excluding 0: {'YES' if ok_a else 'NO'} "
          f"({w['diff_vs_frozen']:+.4f} [{w['ci_low']:+.4f}, {w['ci_high']:+.4f}])")
    print(f"(b) stage 3: winner not worse than frozen on 2011-2014:      {'YES' if ok_b else 'NO'} ({c3['diff']:+.4f})")
    print("=> " + ("ADD 'LSTM (tuned)' to the test as an additional secondary row (primary unchanged)" if adopt
                   else "KEEP the frozen LSTM only; tuning did not help"))

    if args.quick:
        print("\n(quick run: nothing saved)")
        return
    MODELS.mkdir(parents=True, exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
    s2.to_csv(RESULTS / "tune_lstm_final.csv", index=False)
    (MODELS / "lstm_tuned_config.json").write_text(json.dumps(
        {"winner": cfgs[winner], "winner_id": winner, "adopt": adopt, "stage2": w.to_dict(), "stage3_diff": c3,
         "frozen": FROZEN, "window": W, "n_random_configs": n_cfg, "search_seed": args.seed,
         "fresh_seeds": s2_seeds, "device": str(dev)}, indent=1, default=float))
    pd.DataFrame({"LSTM (tuned)": ens[winner], TARGET: df[TARGET].values, "split": split},
                 index=df.index).to_parquet(PROCESSED / "lstm_tuned_preds.parquet")   # test rows NOT looked at

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ylo, yhi = 0.0545, 0.0650
    r = search.iloc[1:]
    fig, axs = plt.subplots(2, 4, figsize=(18, 8))

    def refs(ax):
        ax.axhline(fb, color="tab:red", ls="--", lw=1, label=f"frozen LSTM {fb:.4f}")
        ax.axhline(0.0566, color="tab:gray", ls=":", lw=1, label="logistic 0.0566")
        ax.set_ylim(ylo, yhi); ax.set_ylabel("validation Brier (2 seeds)")

    ax = axs[0, 0]
    ax.plot(np.sort(r["val_brier"].values), ".", ms=5); refs(ax); ax.legend(fontsize=7)
    ax.set_xlabel("config, sorted by score")
    ax.set_title(f"All {len(r)} random configs ({int((r['val_brier'] > yhi).sum())} above plot range)")
    ax = axs[0, 1]
    ax.scatter(r["lr"], r["val_brier"], s=12); ax.set_xscale("log"); refs(ax); ax.set_title("learning rate")
    panels = [(axs[0, 2], "batch", [64, 128, 256, 512]), (axs[0, 3], "hidden", [16, 32, 64, 128, 256]),
              (axs[1, 0], "layers", [1, 2, 3]), (axs[1, 1], "cell", ["lstm", "gru"]),
              (axs[1, 2], "bidir", [False, True]), (axs[1, 3], "readout", ["last", "mean"])]
    for ax, col, order in panels:
        for j, v in enumerate(order):
            vals = r.loc[r[col] == v, "val_brier"].values
            ax.scatter(j + np.random.default_rng(1).uniform(-0.15, 0.15, len(vals)), vals, s=12, alpha=0.7)
            if len(vals):
                ax.plot([j - 0.25, j + 0.25], [np.median(vals)] * 2, color="k", lw=2)
        ax.set_xticks(range(len(order))); ax.set_xticklabels([str(o) for o in order])
        refs(ax); ax.set_title(f"{col} (black bar = median)")
    fig.suptitle(f"LSTM/GRU hyperparameter landscape, W={W}, day-1 M flare, validation 2015-2018")
    fig.tight_layout(); fig.savefig(FIGS / "tune_lstm_landscape.png", dpi=150)
    print("\nSaved: results/tune_lstm_search.csv, results/tune_lstm_final.csv, results/models/lstm_tuned_config.json, "
          "results/figures/tune_lstm_landscape.png, data/processed/lstm_tuned_preds.parquet")


if __name__ == "__main__":
    main()
