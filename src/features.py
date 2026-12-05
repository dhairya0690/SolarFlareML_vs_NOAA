"""
Shared data loading and feature definitions, used by the baselines and every model,
so all methods see exactly the same inputs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

# Feature groups (see build_dataset.py for definitions)
REGION_FEATURES = [
    "n_regions", "area_sum", "area_max", "nn_sum", "nn_max", "ll_max",
    "n_alpha", "n_beta", "n_beta_gamma", "n_delta", "area_delta",
    "n_mc_DEF", "n_mc_EF", "n_pen_K", "n_comp_C", "n_kc", "n_east_limb", "n_returning",
]
HISTORY_FEATURES = [
    *[f"n{c}_{w}d" for c in "CMX" for w in (1, 3, 7, 27)],
    "logmax_1d", "logmax_3d", "days_since_M",
]
ACTIVITY_FEATURES = ["f107_obs", "f107_90d"]
ALL_FEATURES = REGION_FEATURES + HISTORY_FEATURES + ACTIVITY_FEATURES

# heavy-tailed, non-negative features get log1p before scaling
LOG1P = [f for f in ALL_FEATURES if f not in ("logmax_1d", "logmax_3d", "f107_obs", "f107_90d")]

TARGET = "y_M_d1"
NOAA = "noaa_pM_d1"


def _read(name: str) -> pd.DataFrame:
    pq, csv = PROCESSED / f"{name}.parquet", PROCESSED / f"{name}.csv"
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except ImportError:
            pass
    return pd.read_csv(csv)


def load_daily() -> pd.DataFrame:
    df = _read("daily")
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    return df.sort_index()


def load_events() -> pd.DataFrame:
    ev = _read("events")
    ev["date"] = pd.to_datetime(ev["date"])
    return ev


def load_regions() -> pd.DataFrame:
    r = _read("regions")
    r["issue_date"] = pd.to_datetime(r["issue_date"])
    return r


def transform(df: pd.DataFrame, features=ALL_FEATURES) -> pd.DataFrame:
    """log1p on heavy-tailed counts/areas. Scaling and imputation are fitted on train only."""
    X = df[list(features)].astype(float).copy()
    for f in features:
        if f in LOG1P:
            X[f] = np.log1p(X[f].clip(lower=0))
    return X


class Standardizer:
    """Median-impute then z-score, with statistics from the training rows only."""

    def fit(self, X: pd.DataFrame):
        self.median = X.median()
        Xf = X.fillna(self.median)
        self.mean, self.std = Xf.mean(), Xf.std().replace(0, 1.0)
        return self

    def __call__(self, X: pd.DataFrame) -> pd.DataFrame:
        return (X.fillna(self.median) - self.mean) / self.std
