"""
Solar-disk maps for the 2D CNN: one small "image" of the visible Sun per day.

Each sunspot region in the SRS issued on day D (positions valid at 24:00 UTC on D-1, so known
before the 21:00 UTC forecast cut-off) is painted into the grid cell at its position.

Grid (rows x columns = 16 x 32), as seen from Earth:
    rows    latitude  +48 (north, top) ... -48 (south, bottom), 6 degrees per row
    columns central-meridian distance -90 (east limb, left) ... +90 (west limb, right), 5.625 deg per column
One cell is roughly the size of a sunspot region. Regions beyond the grid edge are put in the edge cell.

Channels (8 numbers per cell; several regions in one cell are added up or take the maximum):
    0 area        sum of region areas, log-scaled          size
    1 spots       sum of spot counts, log-scaled           fragmentation
    2 count       number of regions / 3                    crowding
    3 zurich      largest McIntosh class A..F as 1..6, /6  overall complexity
    4 pen_K       1 if a region has a large asymmetric penumbra (McIntosh 2nd letter K)
    5 compact     1 if a region is compact (McIntosh 3rd letter C)
    6 beta_gamma  1 if magnetic class beta-gamma (without delta)
    7 delta       1 if magnetic class includes delta (most flare-prone)
Values are roughly 0..1 so no further scaling is needed. Days without an SRS give an all-zero map.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

H, W = 16, 32
LAT_MAX, CMD_MAX = 48.0, 90.0
CHANNELS = ["area", "spots", "count", "zurich", "pen_K", "compact", "beta_gamma", "delta"]
ZURICH = {"A": 1, "B": 2, "H": 2, "C": 3, "D": 4, "E": 5, "F": 6}
AREA_SCALE, SPOT_SCALE = np.log1p(3000.0), np.log1p(200.0)


def cell(lat, cmd):
    """Grid row and column for a heliographic latitude and central-meridian distance (degrees)."""
    row = np.floor((LAT_MAX - np.asarray(lat, float)) / (2 * LAT_MAX / H)).astype(int)
    col = np.floor((np.asarray(cmd, float) + CMD_MAX) / (2 * CMD_MAX / W)).astype(int)
    return np.clip(row, 0, H - 1), np.clip(col, 0, W - 1)


def build_maps(regions: pd.DataFrame, dates) -> np.ndarray:
    """Return float32 array (len(dates), 8, 16, 32). `regions` has one row per region per issue_date."""
    dates = pd.DatetimeIndex(dates)
    out = np.zeros((len(dates), len(CHANNELS), H, W), dtype=np.float32)
    r = regions[regions["issue_date"].isin(dates)].copy()
    if r.empty:
        return out
    day = pd.Index(dates).get_indexer(r["issue_date"])
    row, col = cell(r["lat"].values, r["cmd"].values)
    mc = r["mcintosh"].fillna("").astype(str).str.upper()
    mag = r["mag_type"].fillna("").astype(str).str.upper()
    delta = mag.str.contains("DELTA").values
    sums = {"area": r["area"].clip(lower=0).values.astype(float),
            "spots": r["nn"].clip(lower=0).values.astype(float),
            "count": np.ones(len(r))}
    maxes = {"zurich": mc.str[0].map(ZURICH).fillna(0).values / 6.0,
             "pen_K": mc.str[1].eq("K").values.astype(float),
             "compact": mc.str[2].eq("C").values.astype(float),
             "beta_gamma": (mag.str.contains("GAMMA").values & ~delta).astype(float),
             "delta": delta.astype(float)}
    for name, v in sums.items():                      # add up, then scale
        np.add.at(out[:, CHANNELS.index(name)], (day, row, col), v)
    out[:, 0] = np.log1p(out[:, 0]) / AREA_SCALE
    out[:, 1] = np.log1p(out[:, 1]) / SPOT_SCALE
    out[:, 2] = out[:, 2] / 3.0
    for name, v in maxes.items():                     # keep the strongest region in the cell
        np.maximum.at(out[:, CHANNELS.index(name)], (day, row, col), v.astype(np.float32))
    return out


def plot_map(m: np.ndarray, title: str, path) -> None:
    """Save a picture of one day's map: area in colour, delta regions circled."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(m[0], cmap="inferno", vmin=0, vmax=1, extent=[-CMD_MAX, CMD_MAX, -LAT_MAX, LAT_MAX],
                   aspect="auto", origin="upper")
    rr, cc = np.nonzero(m[7])
    ax.scatter(-CMD_MAX + (cc + 0.5) * 2 * CMD_MAX / W, LAT_MAX - (rr + 0.5) * 2 * LAT_MAX / H,
               s=160, facecolors="none", edgecolors="cyan", lw=1.5, label="delta region")
    ax.set_xlabel("central-meridian distance (deg; east limb left)")
    ax.set_ylabel("latitude (deg)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.colorbar(im, ax=ax, label="area channel (log-scaled)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
