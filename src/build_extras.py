"""
Extra columns for the extension experiments, saved to data/processed/extras.parquet.
daily.parquet (used by every frozen day-1 model) is NOT touched.

One row per forecast day D (same index as daily.parquet). Everything in the feature
columns is known by NOAA's 22:00 UTC forecast on day D:
  ap_est        NOAA's estimated Ap for day D (in the report issued on D)
  ap_obs_m1     final Ap for D-1 (in the report issued on D)
  ap_max_3d, ap_max_7d, ap_mean_27d   over D-1 back (final values) plus the estimate for D
  ap_lag24/25/26  final Ap 24/25/26 days before D = 27 days (one solar rotation) before
                  D+3 / D+2 / D+1: recurrent coronal-hole storms come back every ~27 days
NOAA benchmarks:
  noaa_pX_d2, noaa_pX_d3       X-flare probability for D+2, D+3 (%)
  noaa_pstorm_d1..d3           mid-latitude P(minor) + P(major-severe storm), as a probability
  noaa_ap_pred_d1..d3          NOAA's predicted Ap for D+1..D+3
Labels:
  ap_d1..d3                    final Ap of day D+k (from the report of D+k+1)
  y_G_d1..d3                   1 if ap_dk >= 30 ("storm day"), NaN if missing

Run:  python src/build_extras.py
"""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import PROCESSED, load_daily  # noqa: E402
from parsers import parse_rsga  # noqa: E402
from parsers_geo import parse_rsga_geo  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STORM_AP = 30


def main() -> None:
    files = sorted((ROOT / "data" / "raw" / "rsga").glob("*/*.txt"))
    rows = []
    for f in files:
        g = parse_rsga_geo(f)
        r = parse_rsga(f)
        g.update({"pX_d2": r["pX_d2"], "pX_d3": r["pX_d3"]})
        rows.append(g)
    geo = pd.DataFrame(rows).drop_duplicates("issue_date").set_index("issue_date")
    geo.index = pd.to_datetime(geo.index)

    # final Ap series: date -> value (from 'Observed' lines)
    obs = geo.dropna(subset=["ap_obs_date", "ap_obs"])
    ap = pd.Series(obs["ap_obs"].values.astype(float), index=pd.to_datetime(obs["ap_obs_date"].values))
    ap = ap[~ap.index.duplicated(keep="last")].sort_index()
    cal = pd.date_range(ap.index.min(), geo.index.max() + timedelta(days=5), freq="D")
    ap = ap.reindex(cal)

    daily = load_daily()
    D = daily.index
    out = pd.DataFrame(index=D)
    g = geo.reindex(D)
    out["ap_est"] = g["ap_est"].astype(float)
    out["ap_obs_m1"] = ap.reindex(D - timedelta(days=1)).values
    # history up to D-1 (final) + D (estimate)
    hist = {}
    for w in (3, 7, 27):
        past = np.column_stack([ap.reindex(D - timedelta(days=j)).values for j in range(1, w)] +
                               [out["ap_est"].values])
        hist[w] = past
    out["ap_max_3d"] = np.nanmax(hist[3], axis=1)
    out["ap_max_7d"] = np.nanmax(hist[7], axis=1)
    out["ap_mean_27d"] = np.nanmean(hist[27], axis=1)
    for lag in (24, 25, 26):
        out[f"ap_lag{lag}"] = ap.reindex(D - timedelta(days=lag)).values

    out["noaa_pX_d2"] = g["pX_d2"].astype(float)
    out["noaa_pX_d3"] = g["pX_d3"].astype(float)
    for k in (1, 2, 3):
        p = (g[f"pstorm_minor_d{k}"].astype(float) + g[f"pstorm_major_d{k}"].astype(float)).clip(upper=99)
        out[f"noaa_pstorm_d{k}"] = p / 100.0
        out[f"noaa_ap_pred_d{k}"] = g[f"ap_pred_d{k}"].astype(float)
        a = ap.reindex(D + timedelta(days=k)).values
        out[f"ap_d{k}"] = a
        out[f"y_G_d{k}"] = np.where(np.isnan(a), np.nan, (a >= STORM_AP).astype(float))

    out.to_parquet(PROCESSED / "extras.parquet")
    split = daily["split"]
    print(f"extras: {out.shape[0]} days x {out.shape[1]} columns -> data/processed/extras.parquet")
    print("\nmissing values (share of days):")
    print(out.isna().mean().round(3).to_string())
    print(f"\nstorm days (Ap >= {STORM_AP}) on D+1 by split:")
    print(out.groupby(split)["y_G_d1"].agg(["count", "sum", "mean"]).round(3).to_string())
    print("\nX days on D+1..3 and NOAA X forecast coverage, validation:")
    v = split.eq("val")
    for k in (1, 2, 3):
        y = (daily.loc[v, f"maxflux_d{k}"] >= 1e-4).sum()
        print(f"  D+{k}: {int(y)} X days")
    print("\nFrozen data check: daily.parquet not modified (this script only reads it).")


if __name__ == "__main__":
    main()
