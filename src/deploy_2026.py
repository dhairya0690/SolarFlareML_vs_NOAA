"""
Deployment retrain on 1997-2025 and a single score on the 2026 holdout (never opened before).

Why: the test on 2019-2025 is finished, so those years can now be used for training. A model you would actually
run today should learn from every year we have. 2026 (318 days, Jan 1 to mid-Nov) is the only data nothing has
ever been fitted to, tuned on or looked at.

Pre-declared (written before 2026 is opened; also recorded in the project log):
  Models      the frozen settings, NOT re-tuned:
                LSTM W=27 (hidden 64, dropout 0.3, lr 1e-3, wd 1e-4, batch 256), 5 seeds, MPS  <- PRIMARY
                MLP+NOAA (hidden (32,), dropout 0.1, same optimiser), 5 seeds, CPU
                logistic regression (C=1, same 35 features)
  Training    all days 1997-2025 (train + val + test splits); scaler fitted on those days.
  Stopping    there is no validation set any more, so each network trains a FIXED number of epochs = the median
              best epoch of its 5 frozen seeds (+1, epochs counted from 0): LSTM 18, MLP+NOAA 28.
              (frozen best epochs: LSTM 19, 11, 17, 11, 30; MLP+NOAA 30, 36, 19, 19, 27)
  PRIMARY     retrained LSTM vs NOAA, Brier, M-class flare on day 1, 2026 holdout.
  SECONDARY   retrained logistic and MLP+NOAA vs NOAA; the FROZEN (1997-2014) LSTM/logistic/MLP+NOAA vs NOAA;
              retrained minus frozen ("did 11 more years of training data help?").
  Caveat      318 days is one partial year (~11 month-blocks for the bootstrap): wide CIs. A check that the
              method still works on brand-new data, not a second proof.

Steps (one at a time):
    python src/deploy_2026.py --check     SAFE. Fixed-epoch rule on the old split: train 1997-2014 with the fixed
                                          epochs, score validation 2015-2018. Should land near the frozen
                                          ensembles (LSTM 0.0556, MLP+NOAA 0.0561, logistic 0.0566).
    python src/deploy_2026.py --train     Train on 1997-2025, save models + predictions for every day.
                                          Does NOT score 2026.
    python src/deploy_2026.py --score     THE holdout score. Runs once (refuses dirty src/ or data/, logs to
                                          results/HOLDOUT_RUN_LOG.txt before scoring, refuses a second run
                                          without --rerun-reason "bug: ...").

Outputs: results/models/deploy_*.pt, deploy_config.json, data/processed/deploy_preds.parquet,
         results/holdout_2026/ (log.txt, metrics.csv, pairs.csv, monthly.csv, figures/)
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
from features import ALL_FEATURES, NOAA, PROCESSED, ROOT, TARGET, Standardizer, load_daily, transform  # noqa: E402

RESULTS, MODELS = ROOT / "results", ROOT / "results" / "models"
W = 27
SEEDS = range(5)
LSTM_CFG = {"hidden": 64, "dropout": 0.3, "lr": 1e-3, "wd": 1e-4, "batch": 256, "epochs": 18}
MLPN_CFG = {"hidden": (32,), "dropout": 0.1, "lr": 1e-3, "wd": 1e-4, "batch": 256, "epochs": 28}
NB = 2000
DEPLOY_COLS = {"lstm": "LSTM (1997-2025)", "mlp_noaa": "MLP+NOAA (1997-2025)", "logistic": "Logistic (1997-2025)"}


class Tee:
    def __init__(self, path):
        self.f, self.out = open(path, "w"), sys.stdout

    def write(self, s):
        self.out.write(s); self.f.write(s)

    def flush(self):
        self.out.flush(); self.f.flush()


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


# --------------------------------------------------------------------------- training
def train_fixed(Xtr, ytr, cfg, seed, device, build):
    """Same loop as train_torch.train_one (AdamW, BCE-with-logits, seeded shuffling) but a FIXED number of
    epochs and no validation set: the weights after the last epoch are kept."""
    import torch
    from torch import nn
    from train_torch import set_seed
    set_seed(seed)
    model = build(Xtr.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    for _ in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    return model


def fit_all(train_splits, device_lstm, save: bool):
    """Fit logistic, MLP+NOAA and LSTM on the given splits. Returns predictions for every day with a target."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from models_torch import MLP, RNN
    from train_seq import make_windows
    from train_torch import predict

    df_all = load_daily().copy()
    df = df_all[df_all[TARGET].notna()]
    tr_all = df_all["split"].isin(train_splits).values
    tr = df["split"].isin(train_splits).values
    y = torch.tensor(df[TARGET].values, dtype=torch.float32)
    out = pd.DataFrame(index=df.index)
    print(f"training days: {int(tr.sum())} ({df.index[tr].min().date()} to {df.index[tr].max().date()})")

    # logistic: identical to baselines.logistic, only the training rows differ
    X = transform(df, ALL_FEATURES)
    Xs = Standardizer().fit(X[tr])(X)
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(Xs[tr].values, df.loc[tr, TARGET].values)
    out[DEPLOY_COLS["logistic"]] = clf.predict_proba(Xs.values)[:, 1]
    print("  logistic done")

    # MLP+NOAA: identical inputs to train_torch.py --noaa
    d2 = df.copy()
    pn = (d2[NOAA] / 100.0).clip(0.005, 0.995)
    d2["noaa_logit"] = np.log(pn / (1 - pn))
    feats_n = list(ALL_FEATURES) + ["noaa_logit"]
    Xn = transform(d2, feats_n)
    Xn = torch.tensor(Standardizer().fit(Xn[tr])(Xn).values, dtype=torch.float32)
    cpu = torch.device("cpu")
    tr_t = torch.tensor(tr)
    probs = []
    for s in SEEDS:
        m = train_fixed(Xn[tr_t], y[tr_t], MLPN_CFG, s, cpu, lambda n: MLP(n, MLPN_CFG["hidden"], MLPN_CFG["dropout"]))
        probs.append(predict(m, Xn, cpu))
        if save:
            torch.save(m.state_dict(), MODELS / f"deploy_mlp_noaa_seed{s}.pt")
    out[DEPLOY_COLS["mlp_noaa"]] = np.mean(probs, axis=0)
    print("  MLP+NOAA done (5 seeds)")

    # LSTM: identical windows to train_seq.py
    sc = Standardizer().fit(transform(df_all[tr_all], list(ALL_FEATURES)))
    Xw = torch.tensor(make_windows(df_all, list(ALL_FEATURES), sc, df.index, W))
    dev = torch.device(device_lstm)
    probs = []
    for s in SEEDS:
        m = train_fixed(Xw[tr_t], y[tr_t], LSTM_CFG, s, dev,
                        lambda n: RNN(n, LSTM_CFG["hidden"], LSTM_CFG["dropout"], cell="lstm"))
        probs.append(predict(m, Xw, dev, bs=1024))
        if save:
            torch.save(m.state_dict(), MODELS / f"deploy_lstm_w27_seed{s}.pt")
        del m
        if dev.type == "mps":
            torch.mps.empty_cache()
    out[DEPLOY_COLS["lstm"]] = np.mean(probs, axis=0)
    print("  LSTM done (5 seeds)")
    out[TARGET], out["split"] = df[TARGET], df["split"]
    return out


# --------------------------------------------------------------------------- scoring helpers
def pair(sub, a, b):
    c = ev.compare(sub["y"].values, sub[a].values, sub[b].values, sub.index.values, metric=ev.brier, n_boot=NB)
    v = "better" if c["ci_high"] < 0 else "worse" if c["ci_low"] > 0 else "n.s."
    return {"model": a, "vs": b, "brier_diff": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"], "verdict": v}


def frozen_preds() -> pd.DataFrame:
    base = pd.read_parquet(PROCESSED / "baseline_preds.parquet")
    f = pd.DataFrame({"y": base[TARGET], "split": base["split"], "NOAA": base["B2_NOAA"],
                      "Climatology": base["B0_climatology"], "Logistic (frozen)": base["B4_logistic"]})
    f["LSTM (frozen)"] = pd.read_parquet(PROCESSED / "lstm_w27_preds.parquet")["LSTM (W=27)"].reindex(f.index)
    f["MLP+NOAA (frozen)"] = pd.read_parquet(PROCESSED / "mlp_noaa_preds.parquet")["MLP+NOAA"].reindex(f.index)
    return f


# --------------------------------------------------------------------------- modes
def do_check(device):
    print("=== CHECK: fixed-epoch rule on the old split (train 1997-2014, score validation 2015-2018) ===")
    p = fit_all(["train"], device, save=False)
    f = frozen_preds()
    v = p[p["split"].eq("val")].join(f[["LSTM (frozen)", "MLP+NOAA (frozen)", "Logistic (frozen)", "NOAA"]]).dropna()
    yv = v[TARGET].values
    for c, ref in [(DEPLOY_COLS["lstm"], "LSTM (frozen)"), (DEPLOY_COLS["mlp_noaa"], "MLP+NOAA (frozen)"),
                   (DEPLOY_COLS["logistic"], "Logistic (frozen)")]:
        print(f"  fixed epochs {c.split(' (')[0]:9s} {ev.brier(yv, v[c].values):.4f}   "
              f"frozen (early stopping) {ev.brier(yv, v[ref].values):.4f}")
    print(f"  NOAA {ev.brier(yv, v['NOAA'].values):.4f}")
    print("Logistic must match exactly (no epochs). The networks should be within ~0.001 of frozen: the fixed-epoch"
          " rule is then a fair stand-in for early stopping. (Small differences are expected: same seeds, but no"
          " early stopping picking the luckiest epoch on validation.)")


def do_train(device):
    MODELS.mkdir(parents=True, exist_ok=True)
    print("=== TRAIN: 1997-2025, fixed epochs, frozen settings ===")
    p = fit_all(["train", "val", "test"], device, save=True)
    p.to_parquet(PROCESSED / "deploy_preds.parquet")
    (MODELS / "deploy_config.json").write_text(json.dumps(
        {"trained_on": "1997-2025 (train+val+test splits)", "lstm": LSTM_CFG, "mlp_noaa": MLPN_CFG,
         "logistic": {"C": 1.0}, "seeds": list(SEEDS), "window": W, "lstm_device": device,
         "commit": git("rev-parse", "--short", "HEAD"), "built": f"{dt.datetime.now():%Y-%m-%d %H:%M}"},
        indent=1, default=str))
    h = p[p["split"].eq("holdout_2026")]
    print(f"Saved data/processed/deploy_preds.parquet and results/models/deploy_*. "
          f"2026 rows predicted: {len(h)} (NOT scored).")


def do_score(rerun_reason):
    commit = git("rev-parse", "--short", "HEAD")
    dirty = git("status", "--porcelain", "--", "src", "data")
    if dirty:
        sys.exit(f"STOP: uncommitted changes in src/ or data/:\n{dirty}\nCommit first.")
    marker = RESULTS / "HOLDOUT_RUN_LOG.txt"
    if marker.exists() and not rerun_reason:
        sys.exit(f"STOP: 2026 has already been scored (see {marker.relative_to(ROOT)}). "
                 "Only after a genuine bug: --rerun-reason \"bug: ...\"")
    with open(marker, "a") as fh:
        fh.write(f"{dt.datetime.now():%Y-%m-%d %H:%M} commit {commit} reason: {rerun_reason or 'first run'}\n")

    out_dir = RESULTS / "holdout_2026"
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out_dir / "log.txt")
    pd.set_option("display.width", 200)
    f = frozen_preds()
    d = pd.read_parquet(PROCESSED / "deploy_preds.parquet")
    h = f[f["split"].eq("holdout_2026")].join(d[list(DEPLOY_COLS.values())]).drop(columns="split")
    assert len(h) and h.index.year.min() == 2026
    print(f"=== 2026 HOLDOUT | commit {commit} | {dt.datetime.now():%Y-%m-%d %H:%M} | days with label: "
          f"{int(h['y'].notna().sum())} ({h.index.min().date()} to {h.index.max().date()}) ===")
    sub = h.dropna()
    print(f"common days {len(sub)} | M-flare days {int(sub['y'].sum())} | base rate {sub['y'].mean():.3f} | "
          f"month-blocks {sub.index.to_period('M').nunique()}")

    prim = sub[["y", DEPLOY_COLS["lstm"], "NOAA"]]
    pp = pair(prim, DEPLOY_COLS["lstm"], "NOAA")
    print(f"\n##### PRIMARY (pre-declared): {DEPLOY_COLS['lstm']} vs NOAA, M-class day 1, Brier #####")
    print(f"Brier LSTM {ev.brier(prim['y'], prim[DEPLOY_COLS['lstm']]):.4f} | NOAA {ev.brier(prim['y'], prim['NOAA']):.4f}")
    print(f"difference {pp['brier_diff']:+.5f}  95% CI [{pp['ci_low']:+.5f}, {pp['ci_high']:+.5f}]  -> {pp['verdict']}")

    cols = [c for c in sub.columns if c != "y"]
    rows = []
    for c in cols:
        lo, hi = ev.bootstrap(sub["y"].values, sub[c].values, sub.index.values, n_boot=NB)
        rows.append({"forecast": c, **ev.evaluate(sub["y"].values, sub[c].values), "bss_ci_low": lo, "bss_ci_high": hi})
    m = pd.DataFrame(rows).sort_values("brier")
    show = ["forecast", "n", "base_rate", "brier", "bss", "bss_ci_low", "bss_ci_high", "auc", "ece",
            "allclear_1pct", "allclear_5pct", "allclear_10pct"]
    print("\n##### All forecasts (same days) #####")
    print(m[show].round(4).to_string(index=False))

    pairs = [pair(sub, c, "NOAA") for c in cols if c not in ("NOAA", "Climatology")]
    for kind in ("LSTM", "MLP+NOAA", "Logistic"):
        pairs.append(pair(sub, f"{kind} (1997-2025)", f"{kind} (frozen)"))
    pairs = pd.DataFrame(pairs)
    print("\n##### Paired Brier differences (negative = first forecast better) #####")
    print(pairs.round(5).to_string(index=False))

    mon = []
    for per, g in sub.groupby(sub.index.to_period("M")):
        mon.append({"month": str(per), "days": len(g), "flare_days": int(g["y"].sum()),
                    **{f"brier {c}": ev.brier(g["y"].values, g[c].values)
                       for c in ["NOAA", DEPLOY_COLS["lstm"], "LSTM (frozen)", DEPLOY_COLS["logistic"]]}})
    mon = pd.DataFrame(mon)
    print("\n##### By month #####")
    print(mon.round(4).to_string(index=False))

    m.to_csv(out_dir / "metrics.csv", index=False); pairs.to_csv(out_dir / "pairs.csv", index=False)
    mon.to_csv(out_dir / "monthly.csv", index=False)
    ev.plot_reliability({c: sub[c].values for c in ["NOAA", DEPLOY_COLS["lstm"], DEPLOY_COLS["logistic"]]},
                        sub["y"].values, out_dir / "figures" / "reliability_2026.png",
                        title="Reliability, M-class day 1, 2026 holdout")
    print(f"\nSaved everything in {out_dir.relative_to(ROOT)}/")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--train", action="store_true")
    g.add_argument("--score", action="store_true")
    ap.add_argument("--device", default="mps", help="device for the LSTM (frozen LSTM used mps)")
    ap.add_argument("--rerun-reason", default=None)
    a = ap.parse_args()
    if a.check:
        do_check(a.device)
    elif a.train:
        do_train(a.device)
    else:
        do_score(a.rerun_reason)


if __name__ == "__main__":
    main()
