"""Checks that sunspot regions are painted in the right cell and channel. Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maps import CHANNELS, build_maps, cell  # noqa: E402


def _regions():
    d1, d2 = pd.Timestamp("1999-06-15"), pd.Timestamp("1999-06-16")
    return pd.DataFrame([
        # from the 1999-06-15 SRS fixture: 8569 N19W59 area 370 EAC nn 21 BETA-GAMMA
        {"issue_date": d1, "lat": 19, "cmd": 59, "area": 370, "mcintosh": "EAC", "nn": 21, "mag_type": "BETA-GAMMA"},
        # S20E02 CAO, and a second region in the same cell
        {"issue_date": d1, "lat": -20, "cmd": -2, "area": 230, "mcintosh": "CAO", "nn": 7, "mag_type": "BETA"},
        {"issue_date": d1, "lat": -21, "cmd": -1, "area": 100, "mcintosh": "FKC", "nn": 30,
         "mag_type": "BETA-GAMMA-DELTA"},
        # next day, beyond the grid edge (should be clipped to the edge cell)
        {"issue_date": d2, "lat": 60, "cmd": -95, "area": 10, "mcintosh": "AXX", "nn": 1, "mag_type": "ALPHA"},
    ])


def test_cell_positions():
    assert cell(19, 59) == (4, 26)        # north is up, west is right
    assert cell(-20, -2) == (11, 15)
    assert cell(60, -95) == (0, 0)        # clipped to the top-left edge
    assert cell(-48.0, 90.0) == (15, 31)


def test_painting():
    dates = pd.to_datetime(["1999-06-14", "1999-06-15", "1999-06-16"])
    m = build_maps(_regions(), dates)
    assert m.shape == (3, len(CHANNELS), 16, 32) and m.dtype == np.float32
    assert m[0].sum() == 0                                   # a day with no SRS regions: empty map
    c = {n: i for i, n in enumerate(CHANNELS)}
    # region 8569
    assert np.isclose(m[1, c["area"], 4, 26], np.log1p(370) / np.log1p(3000))
    assert m[1, c["beta_gamma"], 4, 26] == 1 and m[1, c["delta"], 4, 26] == 0
    assert np.isclose(m[1, c["zurich"], 4, 26], 5 / 6) and m[1, c["compact"], 4, 26] == 1
    # two regions in cell (11, 15): areas and counts add up, flags/classes take the maximum
    assert np.isclose(m[1, c["area"], 11, 15], np.log1p(330) / np.log1p(3000))
    assert np.isclose(m[1, c["count"], 11, 15], 2 / 3)
    assert m[1, c["delta"], 11, 15] == 1 and m[1, c["pen_K"], 11, 15] == 1
    assert np.isclose(m[1, c["zurich"], 11, 15], 1.0)          # F beats C
    # only those two cells are painted on day 1
    assert np.count_nonzero(m[1, c["count"]]) == 2
    # day 2: region clipped into the corner
    assert m[2, c["count"], 0, 0] > 0 and np.count_nonzero(m[2, c["count"]]) == 1
