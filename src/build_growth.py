"""
Region GROWTH features: how fast are the sunspot regions changing, not just how big they are today?

The 35 day-1 features describe the SRS issued on day D only. A classic physical flare precursor is
rapid growth or increasing magnetic complexity over the last day. These features compare the SRS of
day D with the SRS of day D-1 (both are public by NOAA's 22:00 UTC forecast on day D, so they are fair).

Regions are matched by their NOAA region number (number % 10000). A region on D that is missing from
D-1 is "new". New regions at the east limb (central-meridian distance <= -60) are regions that rotated
into view (NOAA renumbers them on return), not regions that emerged, so they do not count as emerged.

Features (all per day D; signed-log scaled: sign(x) * log1p(|x|), because areas are heavy-tailed):
    g_n_emerged     new regions not at the east limb
    g_area_emerged  their total area (millionths of the solar hemisphere)
    g_darea_pos     summed area increase of regions present on both days
    g_darea_neg     summed area decrease (positive number)
    g_darea_max     largest single-region area change (can be negative)
    g_drel_max      largest relative growth, change / max(previous area, 50)
    g_dspots_pos    summed increase in number of spots
    g_n_rapid       regions that grew by >= 100 millionths in a day
    g_n_class_up    regions whose magnetic class became more complex (alpha < beta < gamma < delta)
    g_n_delta_new   regions that have a delta configuration today and did not yesterday (incl. new regions)
If the SRS of D-1 is missing, all ten are NaN (the models fill them with the training median).

Output: data/processed/growth.parquet (index = same days as daily.parquet). daily.parquet is NOT touched.

Run:  python src/build_growth.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import PROCESSED, load_daily, load_regions  # noqa: E402

GROWTH = ["g_n_emerged", "g_area_emerged", "g_darea_pos", "g_darea_neg", "g_darea_max", "g_drel_max",
          "g_dspots_pos", "g_n_rapid", "g_n_class_up", "g_n_delta_new"]
RAPID = 100.0           # millionths of the hemisphere per day
EAST_LIMB = -60         # central-meridian distance (deg) at or beyond which a new number = rotated into view


def _rank(mag: pd.Series) -> np.ndarray:
    m = mag.fillna("").astype(str).str.upper()
    return np.select([m.str.contains("DELTA"), m.str.contains("GAMMA"), m.str.contains("BETA"),
                      m.str.contains("ALPHA")], [4, 3, 2, 1], default=0)


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def growth_features(regions: pd.DataFrame, dates, prev_ok: pd.Series | None = None) -> pd.DataFrame:
    """regions: one row per region per SRS issue day (columns issue_date, region, cmd, area, nn, mag_type).
    dates: the days to produce rows for. prev_ok: bool Series indexed by day, True where that day's SRS exists
    (default: the day has at least one listed region)."""
    dates = pd.DatetimeIndex(dates)
    r = regions[["issue_date", "region", "cmd", "area", "nn", "mag_type"]].copy()
    r["issue_date"] = pd.to_datetime(r["issue_date"])
    r["key"] = r["region"].astype(int) % 10000
    r["area"] = r["area"].fillna(0).clip(lower=0).astype(float)
    r["nn"] = r["nn"].fillna(0).clip(lower=0).astype(float)
    r["rank"] = _rank(r["mag_type"])
    r = r.drop_duplicates(["issue_date", "key"])

    prev = r[["issue_date", "key", "area", "nn", "rank"]].copy()
    prev["issue_date"] = prev["issue_date"] + pd.Timedelta(days=1)       # yesterday's row, filed under today
    prev.columns = ["issue_date", "key", "area_p", "nn_p", "rank_p"]
    m = r.merge(prev, on=["issue_date", "key"], how="left")

    old = m["area_p"].notna()
    new = ~old
    emerged = new & (m["cmd"] > EAST_LIMB)
    d_area = np.where(old, m["area"] - m["area_p"], 0.0)
    d_spots = np.where(old, m["nn"] - m["nn_p"], 0.0)
    m["g_n_emerged"] = emerged.astype(float)
    m["g_area_emerged"] = np.where(emerged, m["area"], 0.0)
    m["g_darea_pos"] = np.maximum(d_area, 0)
    m["g_darea_neg"] = np.maximum(-d_area, 0)
    m["g_darea_max"] = np.where(old, d_area, -np.inf)
    m["g_drel_max"] = np.where(old, d_area / np.maximum(m["area_p"].fillna(0), 50.0), -np.inf)
    m["g_dspots_pos"] = np.maximum(d_spots, 0)
    m["g_n_rapid"] = (old & (d_area >= RAPID)).astype(float)
    m["g_n_class_up"] = (old & (m["rank"] > m["rank_p"].fillna(0))).astype(float)
    m["g_n_delta_new"] = ((m["rank"] == 4) & ~(old & (m["rank_p"].fillna(0) == 4))).astype(float)

    g = m.groupby("issue_date")
    out = pd.DataFrame({
        "g_n_emerged": g["g_n_emerged"].sum(), "g_area_emerged": g["g_area_emerged"].sum(),
        "g_darea_pos": g["g_darea_pos"].sum(), "g_darea_neg": g["g_darea_neg"].sum(),
        "g_darea_max": g["g_darea_max"].max(), "g_drel_max": g["g_drel_max"].max(),
        "g_dspots_pos": g["g_dspots_pos"].sum(), "g_n_rapid": g["g_n_rapid"].sum(),
        "g_n_class_up": g["g_n_class_up"].sum(), "g_n_delta_new": g["g_n_delta_new"].sum(),
    })
    out[["g_darea_max", "g_drel_max"]] = out[["g_darea_max", "g_drel_max"]].replace(-np.inf, 0.0)  # no matched region
    out = out.reindex(dates)
    if prev_ok is None:                          # default: a day "has an SRS" if it lists at least one region
        prev_ok = pd.Series(True, index=pd.DatetimeIndex(r["issue_date"].unique()))
    has_prev = pd.Series(prev_ok.astype(bool).reindex(dates - pd.Timedelta(days=1), fill_value=False).values,
                         index=dates)
    out = out.fillna(0.0)                       # SRS exists but lists no regions today -> no growth
    out.loc[~has_prev.values, :] = np.nan       # no SRS yesterday -> unknown
    return _slog(out[GROWTH])


def main() -> None:
    daily = load_daily()
    prev_ok = ~daily["srs_missing"].astype(bool)
    g = growth_features(load_regions(), daily.index, prev_ok)
    g.to_parquet(PROCESSED / "growth.parquet")
    print(f"growth: {g.shape[0]} days x {g.shape[1]} columns -> data/processed/growth.parquet")
    print(f"days with no previous SRS (all NaN): {int(g.isna().all(axis=1).sum())}")
    raw = pd.DataFrame({c: (np.sign(g[c]) * np.expm1(np.abs(g[c]))) for c in GROWTH})
    print("\nraw-scale summary (all days):")
    print(raw.describe().loc[["mean", "50%", "max"]].round(2).T.to_string())
    print("\nshare of days with any rapid-growth region, by split:")
    print((raw["g_n_rapid"] > 0).groupby(daily["split"]).mean().round(3).to_string())
    print("\nFrozen data check: daily.parquet not modified.")


if __name__ == "__main__":
    main()
