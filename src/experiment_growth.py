"""
Experiment: do region GROWTH features help? (validation 2015-2018 only; test years not scored)

Question: adding the 10 growth features (build_growth.py) to the 35 day-1 features, does the forecast improve?
For each model the SAME settings are trained twice, once on 35 features and once on 35 + 10, 5 seeds each:
    Logistic (C=1) | MLP (64,32), dropout 0.1 | LSTM W=27 (hidden 64, dropout 0.3, M_d1 only)
Targets: M_d1 (main), M_d2, M_d3 (does growth matter more at longer lead? logistic and MLP only).
Settings are the frozen day-1 settings, nothing is tuned here.

Decision rule, declared before running:
  * Primary comparison: M_d1, paired Brier difference "with growth minus without", MLP and LSTM.
  * If the 95% CI of either excludes zero on the good side, that model + growth joins the test as an
    ADDITIONAL secondary row. Nothing already frozen is replaced; the primary result stays the frozen
    day-1 LSTM (35 features) vs NOAA.
  * Otherwise growth features are reported as "tested, no gain", which is a result too.
  * Several comparisons are made (about 8), so one borderline result among them is weak evidence.

Run (python src/build_growth.py first):
    python src/experiment_growth.py --device mps
    python src/experiment_growth.py --quick --device mps      M_d1 only, 1 seed (smoke test)

Outputs: results/growth_metrics.csv, results/growth_pairs.csv, data/processed/growth_<task>_preds.parquet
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
from build_growth import GROWTH  # noqa: E402
from features import ALL_FEATURES, PROCESSED, ROOT, Standardizer, load_daily, transform  # noqa: E402
from train_horizons import make_label  # noqa: E402

RESULTS = ROOT / "results"
M1 = 1e-5
MLP_CFG = {"hidden": (64, 32), "dropout": 0.1, "lr": 1e-3, "wd": 1e-4, "batch": 256}
LSTM_CFG = {"hidden": 64, "dropout": 0.3, "lr": 1e-3, "wd": 1e-4, "batch": 256}
W = 27


def main() -> None:
    import torch
    from sklearn.linear_model import LogisticRegression
    from models_torch import MLP, RNN
    from train_seq import make_windows
    from train_torch import pick_device, predict, train_one

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    dev, cpu = pick_device(args.device), torch.device("cpu")
    seeds = [0] if args.quick else list(range(5))
    tasks = [("M_d1", 1)] if args.quick else [("M_d1", 1), ("M_d2", 2), ("M_d3", 3)]
    print(f"PyTorch {torch.__version__} | LSTM on {dev}, MLP on cpu | seeds {len(seeds)} | tasks {[t for t, _ in tasks]}")

    gpath = PROCESSED / "growth.parquet"
    if not gpath.exists():
        sys.exit("data/processed/growth.parquet not found: run  python src/build_growth.py  first")
    g = pd.read_parquet(gpath)
    g.index = pd.to_datetime(g.index)
    df_all = load_daily().join(g, how="left")
    featsets = {"": list(ALL_FEATURES), "+growth": list(ALL_FEATURES) + GROWTH}
    is_tr = df_all["split"].eq("train")
    scalers = {k: Standardizer().fit(transform(df_all[is_tr], f)) for k, f in featsets.items()}
    print(f"growth features missing on {g.isna().all(axis=1).mean():.1%} of days (filled with the training median)")

    metrics, pairs = [], []
    coef_report = None
    t_start = time.time()
    for task, k in tasks:
        t0 = time.time()
        y_all = make_label(df_all, "flare", M1, k)
        df = df_all[y_all.notna()]
        y_np = y_all[df.index].values.astype(np.float32)
        train, val = df["split"].eq("train").values, df["split"].eq("val").values
        yt, tr, va = torch.tensor(y_np), torch.tensor(train), torch.tensor(val)
        print(f"\n=== {task}: train {train.sum()} days | val {val.sum()} days ({int(y_np[val].sum())} events)")
        preds = {}
        for tag, feats in featsets.items():
            sc = scalers[tag]
            Xf = sc(transform(df, feats)).values.astype(np.float32)
            lr = LogisticRegression(C=1.0, max_iter=5000).fit(Xf[train], y_np[train])
            preds["Logistic" + tag] = pd.Series(lr.predict_proba(Xf)[:, 1], index=df.index)
            if task == "M_d1" and tag:
                coef = pd.Series(np.abs(lr.coef_[0]), index=feats).rank(ascending=False).astype(int)
                coef_report = pd.DataFrame({"coef": lr.coef_[0], "rank_of_45": coef}).loc[GROWTH]
            Xt = torch.tensor(Xf)
            probs = []
            for s in seeds:
                m, _, _ = train_one(Xt[tr], yt[tr], Xt[va], yt[va], MLP_CFG, s, cpu,
                                    build=lambda n, c: MLP(n, c["hidden"], c["dropout"]))
                probs.append(predict(m, Xt, cpu))
            preds["MLP" + tag] = pd.Series(np.mean(probs, axis=0), index=df.index)
            if task == "M_d1":
                Xw = torch.tensor(make_windows(df_all, feats, sc, df.index, W))
                probs = []
                for s in seeds:
                    m, _, _ = train_one(Xw[tr], yt[tr], Xw[va], yt[va], LSTM_CFG, s, dev,
                                        build=lambda n, c: RNN(n, c["hidden"], c["dropout"], cell="lstm"))
                    probs.append(predict(m, Xw, dev))
                preds["LSTM" + tag] = pd.Series(np.mean(probs, axis=0), index=df.index)
            print(f"  {tag or 'base':8s} done  [{(time.time() - t0) / 60:.1f} min]")

        out = pd.DataFrame(preds)
        out["y"], out["split"] = y_all[df.index], df["split"]
        out.to_parquet(PROCESSED / f"growth_{task}_preds.parquet")
        if "NOAA" not in out and f"noaa_pM_d{k}" in df:
            out["NOAA"] = df[f"noaa_pM_d{k}"] / 100.0
        sub = out[out["split"].eq("val")].dropna()
        yv, dates = sub["y"].values, sub.index.values
        for c in [c for c in out.columns if c not in ("y", "split")]:
            lo, hi = ev.bootstrap(yv, sub[c].values, dates, n_boot=500)
            metrics.append({"task": task, "forecast": c, **ev.evaluate(yv, sub[c].values),
                            "bss_ci_low": lo, "bss_ci_high": hi})
        for mname in ("Logistic", "MLP", "LSTM"):
            if mname + "+growth" in out:
                d = ev.compare(yv, sub[mname + "+growth"].values, sub[mname].values, dates, metric=ev.brier, n_boot=1000)
                pairs.append({"task": task, "model": mname, "brier_diff_with_minus_without": d["diff"],
                              "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                              "verdict": "growth helps" if d["ci_high"] < 0 else
                              "growth hurts" if d["ci_low"] > 0 else "no significant difference"})

    metrics, pairs = pd.DataFrame(metrics), pd.DataFrame(pairs)
    if not args.quick:
        metrics.to_csv(RESULTS / "growth_metrics.csv", index=False)
        pairs.to_csv(RESULTS / "growth_pairs.csv", index=False)
    pd.set_option("display.width", 190)
    print(f"\n=== validation 2015-2018 | total {(time.time() - t_start) / 60:.1f} min ===")
    cols = ["task", "forecast", "brier", "bss", "bss_ci_low", "bss_ci_high", "auc", "ece", "allclear_5pct", "allclear_10pct"]
    print(metrics[cols].round(4).to_string(index=False))
    print("\nPaired Brier difference, with growth minus without (negative = growth helps):")
    print(pairs.round(4).to_string(index=False))
    if coef_report is not None:
        print("\nLogistic coefficients of the growth features (M_d1, standardised inputs; rank among all 45 by |coef|):")
        print(coef_report.round(3).to_string())
    if "M_d1" in metrics["task"].values and not args.quick:
        print("\nCheck vs frozen day-1: logistic 0.0566, MLP 0.0567, LSTM 0.0556 (base rows above should match)")
    print("Saved: results/growth_metrics.csv, results/growth_pairs.csv, data/processed/growth_*_preds.parquet")


if __name__ == "__main__":
    main()
