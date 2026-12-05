"""
Step 3: calibration. Does correcting the probability scale make the forecasts more trustworthy?

A calibrator is a small 1-input function fitted after the model: it takes the model's probability
and returns a corrected probability, like a calibration curve for a sensor. Two kinds:
    Platt     smooth S-curve: p_new = sigmoid(a * logit(p) + b). 2 numbers, hard to overfit.
    isotonic  any staircase that only goes up. Flexible, but needs more data.
Both keep the ORDER of the days (a higher input never gets a lower output). So they can change
Brier, log-loss and calibration error, but NOT the ranking metrics (AUC, TSS) and, for Platt,
not the all-clear fraction, which depends only on how the days are ordered.

Honest testing: the models already used the validation years (2015-2018) for early stopping,
and the calibrator must be fitted on data the model did not train on, so it is fitted on
validation too. To avoid scoring it on the same days it was fitted on, we use leave-one-year-out:
fit on 3 validation years, apply to the 4th, repeat for each year. The final calibrators (fitted on
all 4 years) are saved and applied to the sealed test days, which are NOT scored here.

NOAA's own forecast is recalibrated too ("what if NOAA corrected its scale?"), for a fair
calibrated-vs-calibrated comparison.

Also checks the step-1 hypothesis: are forecasts too high in the validation years because the
training years had more flares (24% of days vs 9%)?

Run:  python src/calibrate.py      (needs steps 1 and 2 to have been run)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from features import PROCESSED, ROOT, TARGET, load_daily  # noqa: E402

RESULTS = ROOT / "results"
EPS = 1e-3
SOURCES = {                                   # name: (file, column)
    "NOAA": ("baseline_preds.parquet", "B2_NOAA"),
    "Logistic": ("baseline_preds.parquet", "B4_logistic"),
    "MLP": ("mlp_preds.parquet", "MLP"),
    "MLP+NOAA": ("mlp_noaa_preds.parquet", "MLP+NOAA"),
}


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Platt:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
        return self

    def __call__(self, p):
        return self.m.predict_proba(logit(p)[:, None])[:, 1]

    def params(self):
        return {"a": float(self.m.coef_[0, 0]), "b": float(self.m.intercept_[0])}


class Isotonic:
    def fit(self, p, y):
        self.m = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(p, y)
        return self

    def __call__(self, p):
        return self.m.predict(p)

    def params(self):
        return {"x": self.m.X_thresholds_.tolist(), "y": self.m.y_thresholds_.tolist()}


METHODS = {"Platt": Platt, "isotonic": Isotonic}


def main() -> None:
    df = load_daily()
    cols = {}
    for name, (file, col) in SOURCES.items():
        path = PROCESSED / file
        if not path.exists():
            sys.exit(f"Missing {path}. Run the earlier steps first.")
        cols[name] = pd.read_parquet(path)[col]
    data = pd.concat([pd.DataFrame(cols), df[[TARGET, "split"]]], axis=1, join="inner")
    data = data[data[TARGET].notna()]

    val = data[data["split"].eq("val")].dropna()                 # same days for every forecast
    later = data[data["split"].isin(["test", "holdout_2026"])]   # sealed: transformed, NOT scored
    y, dates, years = val[TARGET].values, val.index.values, val.index.year.values
    print(f"validation: {len(val)} days, {y.mean():.1%} M-days, years {sorted(set(years))}")

    # ---- 1) hypothesis check: forecast level vs what happened, per year ----
    yearly = val.groupby(val.index.year).agg(days=(TARGET, "size"), observed=(TARGET, "mean"),
                                             **{f"mean_{k}": (k, "mean") for k in SOURCES})
    print("\nAverage forecast vs observed share of M-days (raw, before calibration):")
    print(yearly.round(3).to_string())

    # ---- 2) leave-one-year-out calibration on the validation years ----
    preds = {(m, "raw"): val[m].values for m in SOURCES}
    final_cal, saved = {}, pd.DataFrame(index=data.index)
    for m in SOURCES:
        p = val[m].values
        for meth, Cls in METHODS.items():
            oof = np.full(len(p), np.nan)
            for yr in sorted(set(years)):
                fit_rows, apply_rows = years != yr, years == yr
                oof[apply_rows] = Cls().fit(p[fit_rows], y[fit_rows])(p[apply_rows])
            preds[(m, meth)] = oof
            cal = Cls().fit(p, y)                                  # final: all 4 validation years
            final_cal[f"{m}|{meth}"] = cal.params()
            col = pd.Series(np.nan, index=data.index)
            col[val.index] = oof
            if len(later):
                ok = later[m].notna()
                col[later.index[ok]] = cal(later.loc[ok, m].values)
            saved[f"{m}|{meth}"] = col
        saved[f"{m}|raw"] = data[m]

    # ---- 3) score every version on validation (out-of-fold) ----
    rows = []
    for (m, meth), p in preds.items():
        lo, hi = ev.bootstrap(y, p, dates, n_boot=500)
        rows.append({"model": m, "calibration": meth, **ev.evaluate(y, p), "bss_ci_low": lo, "bss_ci_high": hi})
    metrics = pd.DataFrame(rows)

    # best calibration per model (lowest out-of-fold Brier), then paired tests
    best = metrics.loc[metrics.groupby("model")["brier"].idxmin(), ["model", "calibration"]]
    best = dict(zip(best["model"], best["calibration"]))
    tests = []

    def test(a, b, label):
        c = ev.compare(y, preds[a], preds[b], dates, metric=ev.brier, n_boot=500)
        tests.append({"comparison": label, "brier_diff": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                      "verdict": ("first better" if c["ci_high"] < 0 else
                                  "first worse" if c["ci_low"] > 0 else "not significantly different")})

    for m in SOURCES:
        if best[m] != "raw":
            test((m, best[m]), (m, "raw"), f"{m} {best[m]} vs {m} raw")
    for m in ["Logistic", "MLP", "MLP+NOAA"]:
        test((m, best[m]), ("NOAA", "raw"), f"{m} {best[m]} vs NOAA raw")
        if best["NOAA"] != "raw":
            test((m, best[m]), ("NOAA", best["NOAA"]), f"{m} {best[m]} vs NOAA {best['NOAA']}")
    tests = pd.DataFrame(tests)

    # ---- save ----
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    (RESULTS / "models").mkdir(parents=True, exist_ok=True)
    metrics.to_csv(RESULTS / "calibration_val_metrics.csv", index=False)
    tests.to_csv(RESULTS / "calibration_tests.csv", index=False)
    yearly.to_csv(RESULTS / "calibration_yearly.csv")
    saved.to_parquet(PROCESSED / "calibrated_preds.parquet")
    (RESULTS / "models" / "calibrators.json").write_text(json.dumps(
        {"best": best, "fitted_on": "validation 2015-2018", "calibrators": final_cal}, indent=1))
    ev.plot_reliability({f"{m} raw": preds[(m, "raw")] for m in SOURCES}, y,
                        RESULTS / "figures" / "calibration_before_val.png", title="Before calibration (val 2015-2018)")
    ev.plot_reliability({f"{m} {best[m]}": preds[(m, best[m])] for m in SOURCES}, y,
                        RESULTS / "figures" / "calibration_after_val.png",
                        title="After calibration, out-of-fold (val 2015-2018)")

    # ---- report ----
    pd.set_option("display.width", 170)
    show = ["model", "calibration", "mean_p", "brier", "bss", "bss_ci_low", "bss_ci_high", "log_loss", "ece",
            "auc", "allclear_5pct", "allclear_10pct"]
    print(f"\n=== validation 2015-2018, calibration scored out-of-fold (leave one year out) ===")
    print(f"observed share of M-days: {y.mean():.3f}")
    print(metrics[show].round(4).to_string(index=False))
    print("\nBest per model:", best)
    print("Platt parameters (a = slope, b = shift; a=1, b=0 means no change):")
    for m in SOURCES:
        a_b = final_cal[f"{m}|Platt"]
        print(f"  {m:9s} a={a_b['a']:.2f}  b={a_b['b']:.2f}")
    print()
    print(tests.round(4).to_string(index=False))
    print("\nSaved: results/calibration_*.csv, results/figures/calibration_*.png, results/models/calibrators.json")


if __name__ == "__main__":
    main()
