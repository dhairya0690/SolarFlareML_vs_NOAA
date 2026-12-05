"""
Step 1: train the MLP in PyTorch and compare it with NOAA and logistic regression.

What it does
  1. Same inputs as the baselines: 35 features, log1p, standardised with TRAIN statistics only.
  2. Small hyperparameter search (6 configs x 3 seeds). Each run trains on 1997-2014 and
     stops early when the validation (2015-2018) Brier score stops improving.
  3. The best config is retrained with 5 seeds; the forecast is the average of the 5 models
     (an "ensemble", which smooths out the luck of the random starting weights).
  4. Scores on the validation years only. The test years stay sealed: their predictions are
     saved for the final run but NOT scored here.

Note: validation is used both to stop training and to pick the config, so the validation score
is slightly optimistic. That is exactly why the sealed test years exist.

Step 2 adds --noaa: NOAA's own day-1 forecast (issued 22:00 UTC on day D, so fair to use) becomes
a 36th input, as logit(p). Outputs get a "mlp_noaa" prefix so step-1 files are untouched. The report
then also includes logistic regression + NOAA and the step-1 MLP, to show where any gain comes from.

Run (from the repo folder, venv active):
    python src/train_torch.py                    step 1: 35 features
    python src/train_torch.py --noaa             step 2: 35 features + NOAA forecast
    python src/train_torch.py --noaa --quick     smoke test (~20 s)

Outputs
    results/mlp_search.csv           every config tried and its validation Brier
    results/mlp_metrics.csv          MLP vs NOAA vs logistic on the validation years
    results/mlp_vs_others.csv        paired Brier differences with 95% confidence intervals
    results/figures/mlp_reliability_val.png, results/figures/mlp_training_curve.png
    results/models/mlp_seed*.pt, results/models/mlp_config.json
    data/processed/mlp_preds.parquet (all days, incl. sealed test days, for the final run)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from features import (ALL_FEATURES, NOAA, PROCESSED, ROOT, TARGET, Standardizer,  # noqa: E402
                      load_daily, transform)
from models_torch import MLP  # noqa: E402

RESULTS = ROOT / "results"
MODELS = RESULTS / "models"
FIGS = RESULTS / "figures"

GRID = [{"hidden": h, "dropout": d, "lr": 1e-3, "wd": 1e-4, "batch": 256}
        for h in [(32,), (64, 32), (128, 64)] for d in [0.1, 0.3]]


def pick_device(name: str) -> torch.device:
    # Apple's MPS is slower than CPU for a network this small, so "auto" = CUDA if present, else CPU.
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, device, bs: int = 4096) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(X[i:i + bs].to(device))).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out).numpy()


def _build_mlp(n_in: int, cfg: dict) -> nn.Module:
    return MLP(n_in, cfg["hidden"], cfg["dropout"])


def train_one(Xtr, ytr, Xva, yva, cfg, seed, device, max_epochs=300, patience=25, build=None):
    """Train one network. Returns the weights from the epoch with the best validation Brier.
    `build(n_inputs, cfg)` makes the model; default is the MLP. Step 4 passes the CNN / LSTM."""
    set_seed(seed)
    model = (build or _build_mlp)(Xtr.shape[-1], cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    loss_fn = nn.BCEWithLogitsLoss()               # log-loss on probabilities: rewards honest probabilities
    gen = torch.Generator().manual_seed(seed)
    yva_np = yva.numpy()
    best, best_ep, wait, best_state, hist = np.inf, 0, 0, None, []

    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)  # shuffle days each epoch
        total = 0.0
        for i in range(0, len(Xtr), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_brier = ev.brier(yva_np, predict(model, Xva, device))
        hist.append({"epoch": ep, "train_logloss": total / len(Xtr), "val_brier": val_brier})
        if val_brier < best - 1e-6:                # improved: remember these weights
            best, best_ep, wait = val_brier, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:                   # early stopping: no gain for `patience` epochs
                break
    model.load_state_dict(best_state)
    return model, {"val_brier": best, "best_epoch": best_ep, "epochs_run": ep + 1}, hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--noaa", action="store_true", help="add NOAA's day-1 forecast as an input")
    ap.add_argument("--quick", action="store_true", help="1 config, 1 seed (smoke test)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    args = ap.parse_args()
    device = pick_device(args.device)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print(f"PyTorch {torch.__version__} on {device}")

    # ---- data: identical preprocessing to the logistic baseline ----
    df = load_daily()
    df = df[df[TARGET].notna()]
    train, val = df["split"].eq("train"), df["split"].eq("val")
    feats, tag, label = list(ALL_FEATURES), "mlp", "MLP"
    if args.noaa:
        df = df.copy()
        pn = (df[NOAA] / 100.0).clip(0.005, 0.995)           # NOAA's forecast as a probability
        df["noaa_logit"] = np.log(pn / (1 - pn))              # logit: spreads out 1%..99% sensibly
        feats, tag, label = feats + ["noaa_logit"], "mlp_noaa", "MLP+NOAA"
    X = transform(df, feats)
    sc = Standardizer().fit(X[train])
    Xs = torch.tensor(sc(X).values, dtype=torch.float32)
    y = torch.tensor(df[TARGET].values, dtype=torch.float32)
    tr, va = torch.tensor(train.values), torch.tensor(val.values)
    Xtr, ytr, Xva, yva = Xs[tr], y[tr], Xs[va], y[va]
    print(f"{len(feats)} input features | train {len(Xtr)} days ({ytr.mean():.1%} M-days) | val {len(Xva)} days ({yva.mean():.1%} M-days)")

    # ---- 1) hyperparameter search on the validation years ----
    grid, seeds = (GRID[2:3], [0]) if args.quick else (GRID, [0, 1, 2])
    rows, t0 = [], time.time()
    for cfg in grid:
        scores = []
        for s in seeds:
            _, info, _ = train_one(Xtr, ytr, Xva, yva, cfg, s, device)
            scores.append(info["val_brier"])
            rows.append({"hidden": str(cfg["hidden"]), "dropout": cfg["dropout"], "seed": s, **info})
        print(f"  hidden={str(cfg['hidden']):10s} dropout={cfg['dropout']}  "
              f"val Brier {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
    search = pd.DataFrame(rows)
    summary = search.groupby(["hidden", "dropout"])["val_brier"].mean().sort_values()
    best_key = summary.index[0]
    best_cfg = next(c for c in grid if (str(c["hidden"]), c["dropout"]) == best_key)
    print(f"search took {time.time() - t0:.0f} s; best config: hidden={best_key[0]} dropout={best_key[1]}")

    # ---- 2) final ensemble: best config x 5 seeds ----
    final_seeds = [0] if args.quick else [0, 1, 2, 3, 4]
    MODELS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    probs, seed_info, curve = [], [], None
    for s in final_seeds:
        model, info, hist = train_one(Xtr, ytr, Xva, yva, best_cfg, s, device)
        probs.append(predict(model, Xs, device))
        seed_info.append({"seed": s, **info})
        torch.save(model.state_dict(), MODELS / f"{tag}_seed{s}.pt")
        curve = curve or hist
    p_mlp = pd.Series(np.mean(probs, axis=0), index=df.index, name=label)

    (MODELS / f"{tag}_config.json").write_text(json.dumps({
        "config": {**best_cfg, "hidden": list(best_cfg["hidden"])}, "features": feats,
        "seeds": seed_info,
        "standardizer": {"median": sc.median.to_dict(), "mean": sc.mean.to_dict(), "std": sc.std.to_dict()},
    }, indent=2, default=float))
    search.to_csv(RESULTS / f"{tag}_search.csv", index=False)
    out = pd.DataFrame({label: p_mlp, TARGET: df[TARGET], "split": df["split"]})
    out.to_parquet(PROCESSED / f"{tag}_preds.parquet")

    # ---- 3) validation comparison on the same days for every forecast ----
    base = pd.read_parquet(PROCESSED / "baseline_preds.parquet")
    extra = {}
    if args.noaa:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1.0, max_iter=5000).fit(Xs.numpy()[train.values], df.loc[train, TARGET].values)
        extra["Logistic+NOAA"] = pd.Series(lr.predict_proba(Xs.numpy())[:, 1], index=df.index)
        step1 = PROCESSED / "mlp_preds.parquet"
        if step1.exists():
            extra["MLP (step 1)"] = pd.read_parquet(step1)["MLP"]
    cols_in = {label: p_mlp, **extra, "B4_logistic": base["B4_logistic"], "B2_NOAA": base["B2_NOAA"]}
    comp = pd.concat([pd.DataFrame(cols_in), df[[TARGET, "split"]]], axis=1, join="inner")
    sub = comp[comp["split"].eq("val")].dropna()
    yv, dates = sub[TARGET].values, sub.index.values
    fc = {k: sub[k].values for k in cols_in}

    metrics = []
    for name, p in fc.items():
        lo, hi = ev.bootstrap(yv, p, dates, n_boot=500)
        metrics.append({"forecast": name, **ev.evaluate(yv, p), "bss_ci_low": lo, "bss_ci_high": hi})
    metrics = pd.DataFrame(metrics)
    pairs = []
    for other in [k for k in fc if k != label]:
        c = ev.compare(yv, fc[label], fc[other], dates, metric=ev.brier, n_boot=500)
        pairs.append({f"{label}_vs": other, "brier_diff": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                      "verdict": (f"{label} better" if c["ci_high"] < 0 else
                                  f"{label} worse" if c["ci_low"] > 0 else "not significantly different")})
    pairs = pd.DataFrame(pairs)
    metrics.to_csv(RESULTS / f"{tag}_metrics.csv", index=False)
    pairs.to_csv(RESULTS / f"{tag}_vs_others.csv", index=False)
    ev.plot_reliability(fc, yv, FIGS / f"{tag}_reliability_val.png",
                        title=f"{label} vs others (val 2015-2018)")

    import matplotlib.pyplot as plt
    h = pd.DataFrame(curve)
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(h["epoch"], h["train_logloss"], label="train log-loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("train log-loss")
    ax2 = ax1.twinx()
    ax2.plot(h["epoch"], h["val_brier"], color="tab:orange", label="val Brier")
    ax2.axvline(seed_info[0]["best_epoch"], ls="--", color="grey")
    ax2.set_ylabel("validation Brier")
    fig.legend(loc="upper right"); ax1.set_title(f"{label} training curve (seed 0); dashed = weights kept")
    fig.tight_layout(); fig.savefig(FIGS / f"{tag}_training_curve.png", dpi=150); plt.close(fig)

    # ---- report ----
    pd.set_option("display.width", 160)
    print("\nPer-seed validation Brier:", [round(d["val_brier"], 4) for d in seed_info],
          "| stopped at epochs:", [d["best_epoch"] for d in seed_info])
    print(f"\n=== validation 2015-2018 ({len(sub)} days) ===")
    cols = ["forecast", "brier", "bss", "bss_ci_low", "bss_ci_high", "log_loss", "ece", "auc", "tss",
            "allclear_5pct"]
    print(metrics[cols].round(4).to_string(index=False))
    print()
    print(pairs.round(4).to_string(index=False))
    print(f"\nSaved: results/{tag}_*.csv, results/figures/{tag}_*.png, results/models/{tag}_*")


if __name__ == "__main__":
    main()
