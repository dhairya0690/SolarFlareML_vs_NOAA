"""
Extra fields from NOAA's RSGA report, for the extension experiments (geomagnetic storms).
Kept separate from parsers.py so the frozen day-1 dataset is untouched. Standard library only.

parse_rsga_geo(path) -> dict with
    issue_date
    ap_obs_date, ap_obs        final ('Observed') planetary Ap for the day before the issue date
    ap_est                     NOAA's estimated Ap for the issue day itself (known at 22:00 UTC)
    ap_pred_d1..d3             NOAA's predicted Ap for D+1..D+3
    pstorm_minor_d1..d3        NOAA mid-latitude probability (%) of minor storm
    pstorm_major_d1..d3        NOAA mid-latitude probability (%) of major-severe storm
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

from parsers import _read, file_date

MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
NUM = r"(\d+|/+)\s*/\s*(\d+|/+)"          # 'Afr/Ap' pair; '///' = missing; tolerates '020/ 22'


def _int(s):
    return int(s) if s and s.isdigit() else None


def parse_rsga_geo(path: str | Path) -> dict:
    text = _read(path)
    d = file_date(path)
    out: dict = {"issue_date": d}

    m = re.search(rf"Observed\s+Afr/Ap\s+(\d+)\s+([A-Za-z]{{3}})\s+{NUM}", text, re.I)
    if m:
        # the date written in the line; the year is the issue year (or the previous one in early January)
        day, mon = int(m[1]), MON.get(m[2].upper())
        obs = None
        for yr in (d.year, d.year - 1):
            try:
                cand = datetime(yr, mon, day).date()
            except (TypeError, ValueError):
                continue
            if timedelta(0) < d - cand <= timedelta(days=5):
                obs = cand
                break
        out["ap_obs_date"], out["ap_obs"] = obs, _int(m[4])
    else:
        out["ap_obs_date"], out["ap_obs"] = None, None

    m = re.search(rf"Estimated\s+Afr/Ap\s+\d+\s+[A-Za-z]{{3}}\s+{NUM}", text, re.I)
    out["ap_est"] = _int(m[2]) if m else None

    m = re.search(rf"Predicted\s+Afr/Ap.*?{NUM}\s*-\s*{NUM}\s*-\s*{NUM}", text, re.I)
    for k in range(3):
        out[f"ap_pred_d{k+1}"] = _int(m[2 * k + 2]) if m else None

    sec = re.search(r"Middle\s+Latitudes(.*?)(?:High\s+Latitudes|\Z)", text, re.I | re.S)
    s = sec[1] if sec else ""
    for label, key in [(r"Minor\s+storm", "minor"), (r"Major[-\s]+severe\s+storm", "major")]:
        m = re.search(rf"{label}\s+(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", s, re.I)
        for k in range(3):
            out[f"pstorm_{key}_d{k+1}"] = int(m[k + 1]) if m else None
    return out
