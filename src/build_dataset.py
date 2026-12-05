"""
Build the daily forecasting table from the raw NOAA files.

One row per forecast day D (the day NOAA issues its 22:00 UTC forecast).

Fairness rule: features use only information available before NOAA's forecast:
  * SRS issued on day D (sunspot regions as of 24:00 UTC on D-1)
  * flares that began before 21:00 UTC on day D (NOAA's analysis window ends 21:00)
  * the 10.7 cm flux reported in the RSGA issued on day D

Labels (day D+1, 00:00-24:00 UTC):
  y_M = 1 if any X-ray flare with true peak flux >= 1e-5 W/m^2 (>= M1.0)
  y_X = 1 if any X-ray flare with true peak flux >= 1e-4 W/m^2 (>= X1.0)
  (y_M_d2, y_M_d3 for days D+2 and D+3)

Flare-scale correction: GOES-15 and earlier satellites reported fluxes scaled by 0.7.
NOAA dropped that factor with GOES-16 (primary from Dec 2019). All older fluxes are
divided by 0.7 so every year is on the same (true) scale.

Outputs (data/processed/):
  daily.parquet    model table (features + NOAA forecast + labels + split)
  events.parquet   every X-ray flare (with corrected flux)
  regions.parquet  every sunspot region per day
  build_report.txt counts, skipped files, label rates per year

Run:  python src/build_dataset.py
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parsers import file_date, parse_events, parse_rsga, parse_srs, srs_returning_regions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOES_R = {"G16", "G17", "G18", "G19"}          # true-scale satellites
GOES_R_START = date(2019, 12, 1)                # SWPC switched primary satellite here
OLD_SCALE = 0.7
M1, X1 = 1e-5, 1e-4
CUTOFF_HHMM = 2100                              # NOAA's analysis window ends 21:00 UTC

SPLITS = [("train", date(1997, 1, 1), date(2014, 12, 31)),
          ("val", date(2015, 1, 1), date(2018, 12, 31)),
          ("test", date(2019, 1, 1), date(2025, 12, 31)),
          ("holdout_2026", date(2026, 1, 1), date(2100, 1, 1))]


# --------------------------------------------------------------------------- load raw
def load_all(raw: Path, log: list[str]):
    rsga_rows, region_rows, event_rows, srs_days = [], [], [], {}
    for f in sorted((raw / "rsga").glob("*/*.txt")):
        r = parse_rsga(f)
        if r["pM_d1"] is None:
            log.append(f"RSGA without probabilities, skipped: {f.name}")
            continue
        rsga_rows.append(r)
    for f in sorted((raw / "srs").glob("*/*.txt")):
        text = f.read_text(encoding="latin-1", errors="replace")
        if "regions with sunspots" not in text.lower():
            log.append(f"SRS without Section I, skipped: {f.name}")
            continue
        regs = parse_srs(f)
        region_rows += regs
        srs_days[file_date(f)] = srs_returning_regions(f)
    for f in sorted((raw / "events").glob("*/*.txt")):
        evs = parse_events(f)
        event_rows += evs
    event_days = {file_date(f) for f in (raw / "events").glob("*/*.txt")}

    rsga = pd.DataFrame(rsga_rows).drop_duplicates("issue_date").set_index("issue_date").sort_index()
    regions = pd.DataFrame(region_rows)
    events = pd.DataFrame(event_rows)
    return rsga, regions, events, srs_days, event_days


def correct_flux(events: pd.DataFrame) -> pd.DataFrame:
    """Put all flares on the true (GOES-R) scale."""
    ev = events.copy()
    true_scale = ev["obs"].isin(GOES_R) | (~ev["obs"].str.match(r"^G(O?\d+)$") & (ev["date"] >= GOES_R_START))
    ev["flux_true"] = np.where(true_scale, ev["peak_flux"], ev["peak_flux"] / OLD_SCALE)
    ev["scaled_from_old"] = ~true_scale
    # event time: begin time, or peak if begin is missing
    hhmm = ev["begin"].fillna(ev["peak"]).fillna(0).astype(int)
    ev["time"] = pd.to_datetime(ev["date"]) + pd.to_timedelta(hhmm // 100, "h") + pd.to_timedelta(hhmm % 100, "m")
    return ev.sort_values("time").reset_index(drop=True)


# --------------------------------------------------------------------------- features
def region_features(regions: pd.DataFrame, srs_returning: dict) -> pd.DataFrame:
    """Aggregate sunspot regions per SRS issue day."""
    r = regions.copy()
    mt = r["mag_type"].fillna("")
    r["is_delta"] = mt.str.contains("DELTA")
    r["is_gamma"] = mt.str.contains("GAMMA") & ~r["is_delta"]
    r["is_beta"] = mt.str.startswith("BETA") & ~r["is_gamma"] & ~r["is_delta"]
    r["is_alpha"] = mt.str.startswith("ALPHA")
    z, p, c = r["mcintosh"].str[0], r["mcintosh"].str[1], r["mcintosh"].str[2]
    r["mc_DEF"] = z.isin(list("DEF"))            # large, bipolar groups
    r["mc_EF"] = z.isin(list("EF"))              # very large groups
    r["pen_K"] = p.eq("K")                       # large asymmetric penumbra
    r["comp_C"] = c.eq("C")                      # compact interior
    r["kc"] = r["pen_K"] & r["comp_C"]           # e.g. Ekc, Fkc: classic flare producers
    r["east_limb"] = r["cmd"] <= -60

    g = r.groupby("issue_date")
    f = pd.DataFrame({
        "n_regions": g.size(),
        "area_sum": g["area"].sum(),
        "area_max": g["area"].max(),
        "nn_sum": g["nn"].sum(),
        "nn_max": g["nn"].max(),
        "ll_max": g["ll"].max(),
        "n_alpha": g["is_alpha"].sum(),
        "n_beta": g["is_beta"].sum(),
        "n_beta_gamma": g["is_gamma"].sum(),
        "n_delta": g["is_delta"].sum(),
        "area_delta": g.apply(lambda x: x.loc[x["is_delta"], "area"].sum(), include_groups=False),
        "n_mc_DEF": g["mc_DEF"].sum(),
        "n_mc_EF": g["mc_EF"].sum(),
        "n_pen_K": g["pen_K"].sum(),
        "n_comp_C": g["comp_C"].sum(),
        "n_kc": g["kc"].sum(),
        "n_east_limb": g["east_limb"].sum(),
    })
    # days whose SRS listed no regions ("None"): fill zeros
    all_days = pd.Index(sorted(srs_returning), name="issue_date")
    f = f.reindex(all_days).fillna(0)
    f["n_returning"] = pd.Series(srs_returning).reindex(all_days).values
    f.index = pd.to_datetime(f.index)
    return f.astype(float)


def flare_history(ev: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Counts and maxima of flares before 21:00 UTC on each forecast day."""
    t = ev["time"].values.astype("datetime64[m]")
    flux = ev["flux_true"].values
    cut = (days + pd.Timedelta(hours=21)).values.astype("datetime64[m]")
    out = {}
    for name, lo in [("C", 1e-6), ("M", M1), ("X", X1)]:
        tt = t[flux >= lo]
        for w in (1, 3, 7, 27):
            start = cut - np.timedelta64(w, "D")
            out[f"n{name}_{w}d"] = np.searchsorted(tt, cut) - np.searchsorted(tt, start)
    # max flux in last 24 h and 72 h (log10; floor at A1 = 1e-8)
    idx_cut = np.searchsorted(t, cut)
    for w in (1, 3):
        idx_lo = np.searchsorted(t, cut - np.timedelta64(w, "D"))
        mx = np.array([flux[a:b].max() if b > a else 1e-8 for a, b in zip(idx_lo, idx_cut)])
        out[f"logmax_{w}d"] = np.log10(np.maximum(mx, 1e-8))
    # days since last >= M1 flare (capped at 365)
    tm = t[flux >= M1]
    j = np.searchsorted(tm, cut) - 1
    since = np.where(j >= 0, (cut - tm[np.clip(j, 0, None)]).astype("timedelta64[m]").astype(float) / 1440, 365)
    out["days_since_M"] = np.minimum(since, 365)
    return pd.DataFrame(out, index=days)


def labels(ev: pd.DataFrame, days: pd.DatetimeIndex, event_days: set) -> pd.DataFrame:
    """Day D+k labels from the events file of day D+k (NaN if that file is missing)."""
    daymax = ev.groupby(ev["date"])["flux_true"].max()
    out = {}
    for k in (1, 2, 3):
        tgt = [(d + timedelta(days=k)).date() for d in days]
        mx = np.array([daymax.get(x, 0.0) if x in event_days else np.nan for x in tgt])
        out[f"maxflux_d{k}"] = mx
        out[f"y_M_d{k}"] = np.where(np.isnan(mx), np.nan, (mx >= M1).astype(float))
        if k == 1:
            out["y_X_d1"] = np.where(np.isnan(mx), np.nan, (mx >= X1).astype(float))
    return pd.DataFrame(out, index=days)


def assign_split(d: pd.Timestamp) -> str:
    for name, a, b in SPLITS:
        if a <= d.date() <= b:
            return name
    return "pre_1997"


# --------------------------------------------------------------------------- main
def save(df: pd.DataFrame, path: Path, index: bool = True) -> Path:
    try:
        df.to_parquet(path.with_suffix(".parquet"), index=index)
        return path.with_suffix(".parquet")
    except ImportError:  # pyarrow missing: fall back to CSV
        df.to_csv(path.with_suffix(".csv"), index=index)
        return path.with_suffix(".csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log: list[str] = []

    print("Parsing raw files ...")
    rsga, regions, events, srs_returning, event_days = load_all(raw, log)
    ev = correct_flux(events)
    print(f"  {len(rsga)} forecasts, {len(regions)} region-days, {len(ev)} X-ray flares")

    # forecast days: every day with a NOAA forecast, 1997 onward
    days = pd.DatetimeIndex(pd.to_datetime(rsga.index), name="date")
    days = days[days >= pd.Timestamp("1997-01-01")]

    reg = region_features(regions, srs_returning)
    hist = flare_history(ev, days)
    lab = labels(ev, days, event_days)

    noaa = rsga.copy()
    noaa.index = pd.to_datetime(noaa.index)
    noaa = noaa.reindex(days)
    noaa_cols = {f"pM_d{k}": f"noaa_pM_d{k}" for k in (1, 2, 3)} | {"pX_d1": "noaa_pX_d1"}
    act = noaa[["f107_obs", "f107_90d"]]

    daily = pd.concat([reg.reindex(days), hist, act, noaa[list(noaa_cols)].rename(columns=noaa_cols), lab], axis=1)
    daily["srs_missing"] = daily["n_regions"].isna()
    daily["split"] = [assign_split(d) for d in daily.index]

    # keep rows with a day-1 label; report what's dropped
    n0 = len(daily)
    daily = daily[daily["y_M_d1"].notna()]
    log.append(f"Dropped {n0 - len(daily)} forecast days with no events file for D+1")
    log.append(f"Rows with missing SRS (features NaN, kept and flagged): {int(daily['srs_missing'].sum())}")

    p1 = save(daily, out / "daily")
    p2 = save(ev, out / "events", index=False)
    p3 = save(regions, out / "regions", index=False)

    # report
    lines = [f"Built {datetime.now():%Y-%m-%d %H:%M}", f"daily: {len(daily)} rows x {daily.shape[1]} cols -> {p1.name}",
             f"events: {len(ev)} flares ({int(ev['scaled_from_old'].sum())} rescaled by 1/0.7) -> {p2.name}",
             f"regions: {len(regions)} rows -> {p3.name}", "", "Rows per split:"]
    lines += [f"  {k:13s} {v}" for k, v in daily["split"].value_counts().sort_index().items()]
    lines += ["", "year  days  M-day rate  X-day rate  NOAA mean pM_d1"]
    y = daily.groupby(daily.index.year)
    for yr, g in y:
        lines.append(f"{yr}  {len(g):4d}    {g['y_M_d1'].mean():6.1%}     {g['y_X_d1'].mean():6.1%}      {g['noaa_pM_d1'].mean():5.1f}")
    lines += ["", "Notes:"] + [f"  {m}" for m in log]
    report = "\n".join(lines)
    (out / "build_report.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
