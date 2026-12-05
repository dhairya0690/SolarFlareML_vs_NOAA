"""Checks the growth features on a tiny hand-made example. Run: python tests/test_growth.py  (or pytest -q)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_growth import GROWTH, growth_features  # noqa: E402

D1, D2, D3 = pd.Timestamp("2015-05-10"), pd.Timestamp("2015-05-11"), pd.Timestamp("2015-05-12")


def _regions():
    rows = [
        # day 1
        dict(issue_date=D1, region=2100, cmd=-10, area=100, nn=5, mag_type="ALPHA"),
        dict(issue_date=D1, region=2101, cmd=20, area=500, nn=20, mag_type="BETA"),
        # day 2: 2100 grows 100 -> 400 and goes alpha -> beta-gamma; 2101 shrinks 500 -> 300 (stays beta);
        #        2102 is new at disk centre with a delta; 2103 is new at the east limb (rotated in)
        dict(issue_date=D2, region=2100, cmd=-5, area=400, nn=12, mag_type="BETA-GAMMA"),
        dict(issue_date=D2, region=2101, cmd=25, area=300, nn=15, mag_type="BETA"),
        dict(issue_date=D2, region=2102, cmd=0, area=200, nn=9, mag_type="BETA-GAMMA-DELTA"),
        dict(issue_date=D2, region=2103, cmd=-70, area=250, nn=6, mag_type="BETA"),
    ]
    return pd.DataFrame(rows)


def _raw(g):
    return pd.DataFrame({c: np.sign(g[c]) * np.expm1(np.abs(g[c])) for c in GROWTH})


def test_day2_values():
    g = growth_features(_regions(), pd.DatetimeIndex([D2]), pd.Series({D1: True, D2: True}))
    r = _raw(g).iloc[0]
    assert round(r["g_n_emerged"]) == 1 and round(r["g_area_emerged"]) == 200      # 2102 only; 2103 is east limb
    assert round(r["g_darea_pos"]) == 300 and round(r["g_darea_neg"]) == 200       # +300 (2100), -200 (2101)
    assert round(r["g_darea_max"]) == 300
    assert abs(r["g_drel_max"] - 3.0) < 1e-6                                       # 300 / max(100, 50)
    assert round(r["g_dspots_pos"]) == 7                                           # 2100: 5 -> 12
    assert round(r["g_n_rapid"]) == 1                                              # only 2100 grew >= 100
    assert round(r["g_n_class_up"]) == 1                                           # 2100 alpha -> beta-gamma
    assert round(r["g_n_delta_new"]) == 1                                          # new region 2102 with delta


def test_missing_previous_day_is_nan():
    g = growth_features(_regions(), pd.DatetimeIndex([D1, D2]), pd.Series({D1: True, D2: True}))
    assert g.loc[D1].isna().all()                  # no SRS on the day before D1
    assert g.loc[D2].notna().all()


def test_day_with_no_regions_is_zero_not_nan():
    g = growth_features(_regions(), pd.DatetimeIndex([D3]), pd.Series({D2: True, D3: True}))
    assert (g.loc[D3] == 0).all()                  # SRS exists but lists nothing: no growth


if __name__ == "__main__":
    for t in (test_day2_values, test_missing_previous_day_is_nan, test_day_with_no_regions_is_zero_not_nan):
        t()
        print("ok", t.__name__)
