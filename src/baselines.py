"""
Baseline forecasts for P(>=M flare on day D+1). Your neural networks must beat these.

    B0 climatology   share of M-flare days in the last 81 days (rolling, no fitting)
    B1 persistence   P(M tomorrow | M in last 24 h) vs P(M tomorrow | none), fit on train
    B2 NOAA          NOAA SWPC's official day-1 M-class probability (the benchmark)
    B3 McIntosh      classic method: each sunspot region's McIntosh class has a historical
                     M-flare rate (fit on train); P = 1 - exp(-sum of rates on the disk)
    B4 logistic      logistic regression on the same features the neural nets will use

Scores are reported on:
    val          2015-2018 (out of sample for every fitted baseline)
    1997-2018    all pre-test years (B1/B3/B4 are partly in-sample here; B0/B2 are not)
The TEST years (2019-2025) are deliberately NOT scored here. They are kept sealed until
the final models are frozen. Predictions for every day are still saved for that final run.

Run:  python src/baselines.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from features import (ALL_FEATURES, NOAA, PROCESSED, ROOT, TARGET, Standardizer,  # noqa: E402
                      load_daily, load_events, load_regions, transform)

RESULTS = ROOT / "results"
M1 = 1e-5


def climatology(df: pd.DataFrame, window: int = 81) -> pd.Series:
    """Share of recent days with an M flare. nM_1d counts flares in the 24 h before 21:00 UTC on D."""
    had_m = (df["nM_1d"] > 0).astype(float)
    return had_m.rolling(window, min_periods=27).mean()


def persistence(df: pd.DataFrame, train: pd.Series) -> tuple[pd.Series, dict]:
    m_today = df["nM_1d"] > 0
    t = df[train]
    p1 = t.loc[m_today[train], TARGET].mean()
    p0 = t.loc[~m_today[train], TARGET].mean()
    return pd.Series(np.where(m_today, p1, p0), index=df.index), {"p_if_M_today": p1, "p_if_quiet": p0}


def mcintosh_poisson(df: pd.DataFrame, train: pd.Series, alpha: float = 10.0) -> tuple[pd.Series, dict]:
    """Flare rate per McIntosh class from (region-day -> M flares from that region next day)."""
    regions, events = load_regions(), load_events()
    regions = regions.assign(reg=regions["region"] % 10000)
    big = events[events["flux_true"] >= M1].copy()
    big["reg"] = big["region"] % 10000
    # M flares per (day, region) and per day without a region
    per_region = big.dropna(subset=["region"]).groupby(["date", "reg"]).size()
    unassigned_per_day = big[big["region"].isna()].groupby("date").size()

    # outcome for each region-day: M flares from that region on the day after the SRS issue date
    target_day = regions["issue_date"] + pd.Timedelta(days=1)
    key = pd.MultiIndex.from_arrays([target_day, regions["reg"]])
    regions["m_next"] = per_region.reindex(key).fillna(0).values

    train_days = df.index[train]
    tr = regions[regions["issue_date"].isin(train_days)]
    global_rate = tr["m_next"].sum() / len(tr)
    g = tr.groupby("mcintosh")["m_next"].agg(["sum", "count"])
    rate = (g["sum"] + alpha * global_rate) / (g["count"] + alpha)        # shrink rare classes
    # flares the SRS can't attribute (e.g. regions behind the limb): constant daily rate
    lam0 = unassigned_per_day.reindex(pd.to_datetime(train_days + pd.Timedelta(days=1))).fillna(0).mean()

    regions["rate"] = regions["mcintosh"].map(rate).fillna(global_rate)
    lam = regions.groupby("issue_date")["rate"].sum().reindex(df.index)
    lam = lam.where(~df["srs_missing"].astype(bool))                       # NaN if SRS missing
    lam = lam.fillna(0).where(~df["srs_missing"].astype(bool))
    p = 1 - np.exp(-(lam + lam0))
    top = rate.sort_values(ascending=False).head(8).round(3).to_dict()
    return p, {"global_rate": global_rate, "unassigned_rate": lam0, "n_classes": len(rate), "top_classes": top}


def logistic(df: pd.DataFrame, train: pd.Series) -> tuple[pd.Series, dict]:
    from sklearn.linear_model import LogisticRegression
    X = transform(df, ALL_FEATURES)
    sc = Standardizer().fit(X[train])
    Xs = sc(X)
    clf = LogisticRegression(C=1.0, max_iter=5000)
    clf.fit(Xs[train].values, df.loc[train, TARGET].values)
    p = pd.Series(clf.predict_proba(Xs.values)[:, 1], index=df.index)
    coefs = pd.Series(clf.coef_[0], index=ALL_FEATURES).sort_values(key=abs, ascending=False)
    return p, {"top_coefs": coefs.head(8).round(3).to_dict()}


def main() -> None:
    df = load_daily()
    train = df["split"].eq("train")
    preds = pd.DataFrame(index=df.index)
    info = {}

    preds["B0_climatology"] = climatology(df)
    preds["B1_persistence"], info["persistence"] = persistence(df, train)
    preds["B2_NOAA"] = df[NOAA] / 100.0
    preds["B3_McIntosh"], info["mcintosh"] = mcintosh_poisson(df, train)
    preds["B4_logistic"], info["logistic"] = logistic(df, train)
    preds[TARGET] = df[TARGET]
    preds["split"] = df["split"]

    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    try:
        preds.to_parquet(PROCESSED / "baseline_preds.parquet")
    except ImportError:
        preds.to_csv(PROCESSED / "baseline_preds.csv")

    models = [c for c in preds.columns if c.startswith("B")]
    periods = {
        "val_2015_2018": df["split"].eq("val"),
        "pretest_1997_2018": df["split"].isin(["train", "val"]),
    }
    rows, comps = [], []
    for pname, mask in periods.items():
        sub = preds[mask].dropna(subset=models + [TARGET])            # same days for every forecast
        y, dates = sub[TARGET].values, sub.index.values
        for m in models:
            r = ev.evaluate(y, sub[m].values)
            lo, hi = ev.bootstrap(y, sub[m].values, dates, n_boot=500)
            rows.append({"period": pname, "forecast": m, **r, "bss_ci_low": lo, "bss_ci_high": hi})
            if m != "B2_NOAA":
                c = ev.compare(y, sub[m].values, sub["B2_NOAA"].values, dates, metric=ev.brier, n_boot=500)
                comps.append({"period": pname, "forecast": m, "brier_minus_NOAA": c["diff"],
                              "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                              "verdict": ("better than NOAA" if c["ci_high"] < 0 else
                                          "worse than NOAA" if c["ci_low"] > 0 else "not significantly different")})
        ev.plot_reliability({m: sub[m].values for m in models}, y, RESULTS / "figures" / f"reliability_{pname}.png",
                            title=f"Baselines: reliability ({pname.replace('_', ' ')})")

    metrics = pd.DataFrame(rows)
    comp = pd.DataFrame(comps)
    metrics.to_csv(RESULTS / "baselines_metrics.csv", index=False)
    comp.to_csv(RESULTS / "baselines_vs_noaa.csv", index=False)
    (RESULTS / "baselines_info.json").write_text(json.dumps(info, indent=2, default=float))

    pd.set_option("display.width", 160)
    cols = ["forecast", "n", "base_rate", "mean_p", "brier", "bss", "bss_ci_low", "bss_ci_high", "ece", "auc", "tss",
            "allclear_5pct"]
    for pname in periods:
        print(f"\n=== {pname} ===")
        print(metrics[metrics["period"] == pname][cols].round(3).to_string(index=False))
        print(comp[comp["period"] == pname][["forecast", "brier_minus_NOAA", "ci_low", "ci_high", "verdict"]]
              .round(4).to_string(index=False))
    print("\nPersistence:", {k: round(v, 3) for k, v in info["persistence"].items()})
    print("McIntosh top classes (M flares per region-day):", info["mcintosh"]["top_classes"])
    print("Logistic top coefficients:", info["logistic"]["top_coefs"])
    print(f"\nSaved: results/baselines_metrics.csv, results/baselines_vs_noaa.csv, results/figures/reliability_*.png")


if __name__ == "__main__":
    main()
