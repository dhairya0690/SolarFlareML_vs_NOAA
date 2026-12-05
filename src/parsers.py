"""
Parsers for the three NOAA SWPC daily text products.

    parse_rsga(path)   -> dict          NOAA's forecast + 10.7 cm flux for one day
    parse_srs(path)    -> list[dict]    one dict per numbered sunspot region
    parse_events(path) -> list[dict]    one dict per GOES X-ray flare (XRA) event

All parsers are case-insensitive (files before ~2000s are UPPERCASE) and return
None for missing values ("////" in NOAA files). They use only the standard library.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from pathlib import Path

FLARE_BASE = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}  # W/m^2 at class 1.0


def file_date(path: str | Path) -> date:
    """Date encoded in the file name, e.g. 20150311RSGA.txt -> 2015-03-11."""
    m = re.match(r"(\d{4})(\d{2})(\d{2})", Path(path).name)
    if not m:
        raise ValueError(f"No date in file name: {path}")
    return date(int(m[1]), int(m[2]), int(m[3]))


def _read(path: str | Path) -> str:
    return Path(path).read_text(encoding="latin-1", errors="replace")


def flare_class_to_flux(cls: str | None) -> float | None:
    """'M2.3' -> 2.3e-5 W/m^2. Returns None if the class can't be read."""
    if not cls:
        return None
    m = re.fullmatch(r"([ABCMX])(\d+(?:\.\d+)?)", cls.strip().upper())
    if not m:
        return None
    return FLARE_BASE[m[1]] * float(m[2])


# --------------------------------------------------------------------------- RSGA
def parse_rsga(path: str | Path) -> dict:
    """
    NOAA's forecast issued at 22:00 UTC on day D for days D+1, D+2, D+3.
    Keys: issue_date, pM_d1..d3, pX_d1..d3, pProton_d1..d3 (percent, 0-100),
          f107_obs, f107_pred_d1..d3, f107_90d.
    """
    text = _read(path)
    out: dict = {"issue_date": file_date(path)}

    def three(label: str, prefix: str):
        m = re.search(rf"^\s*{label}\s+(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", text, re.I | re.M)
        for i in range(3):
            out[f"{prefix}_d{i+1}"] = int(m[i + 1]) if m else None

    three(r"Class\s+M", "pM")
    three(r"Class\s+X", "pX")
    three(r"Proton", "pProton")

    # Section IV only (Section V also has 'Observed' lines).
    sec = re.search(r"IV\.\s+Penticton(.*?)(?:\n\s*V\.|\Z)", text, re.I | re.S)
    s = sec[1] if sec else ""
    m = re.search(r"Observed\s+\d+\s+[A-Z]{3}\s+(\d+)", s, re.I)
    out["f107_obs"] = int(m[1]) if m else None
    m = re.search(r"Predicted\s+.*?(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", s, re.I)
    for i in range(3):
        out[f"f107_pred_d{i+1}"] = int(m[i + 1]) if m else None
    m = re.search(r"90\s+Day\s+Mean\s+\d+\s+[A-Z]{3}\s+(\d+)", s, re.I)
    out["f107_90d"] = int(m[1]) if m else None
    return out


# --------------------------------------------------------------------------- SRS
_SRS_ROW = re.compile(
    r"^\s*(\d{4,5})\s+([NS])(\d{2})([EW])(\d{2})\s+(\d{3})\s+(\d{4})\s+([A-Z]{3})\s+(\d{1,3})\s+(\d{1,3})\s+([A-Z-]+)",
    re.I,
)


def parse_srs(path: str | Path) -> list[dict]:
    """
    Section I ('Regions with Sunspots') of the Solar Region Summary.
    The SRS issued on day D describes the disk at 24:00 UTC on day D-1.
    Keys per region: issue_date, valid_date, region, lat, cmd (central-meridian
    distance, deg; east = negative), carrington_lon, area (millionths of the
    hemisphere), mcintosh, ll (longitudinal extent, deg), nn (number of spots),
    mag_type (e.g. 'BETA-GAMMA-DELTA').
    """
    text = _read(path)
    d = file_date(path)
    # Section I runs from its header to the start of Section IA.
    sec = re.search(r"^I\.\s+Regions with Sunspots.*?$(.*?)^IA\.", text, re.I | re.M | re.S)
    if not sec:
        return []
    rows = []
    for line in sec[1].splitlines():
        m = _SRS_ROW.match(line)
        if not m:
            continue  # header line, 'None', or blank
        lat = int(m[3]) * (1 if m[2].upper() == "N" else -1)
        cmd = int(m[5]) * (-1 if m[4].upper() == "E" else 1)
        rows.append({
            "issue_date": d,
            "valid_date": d - timedelta(days=1),
            "region": int(m[1]),
            "lat": lat,
            "cmd": cmd,
            "carrington_lon": int(m[6]),
            "area": int(m[7]),
            "mcintosh": m[8].upper(),
            "ll": int(m[9]),
            "nn": int(m[10]),
            "mag_type": m[11].upper(),
        })
    return rows


def srs_returning_regions(path: str | Path) -> int:
    """Number of old regions due to rotate back onto the visible disk (Section II)."""
    text = _read(path)
    sec = re.search(r"^II\.\s+Regions Due to Return.*?$(.*)", text, re.I | re.M | re.S)
    if not sec:
        return 0
    return sum(1 for line in sec[1].splitlines() if re.match(r"^\s*\d{4,5}\s+[NS]\d{2}", line, re.I))


# --------------------------------------------------------------------------- events
def _hhmm(tok: str) -> int | None:
    """'0116' -> 116; 'B1300' -> 1300; '////' -> None."""
    digits = re.sub(r"\D", "", tok)
    return int(digits) if len(digits) == 4 else None


def parse_events(path: str | Path) -> list[dict]:
    """
    GOES X-ray flare events (type XRA) from an 'Edited Events' file.
    Keys: date, event, begin, peak, end (HHMM UTC as int, None if missing),
          obs (satellite), cls (e.g. 'M2.3'), peak_flux (W/m^2), region (or None).
    """
    text = _read(path)
    d = file_date(path)
    rows = []
    for line in text.splitlines():
        if line.startswith("#") or " XRA " not in line.upper():
            continue
        tok = line.replace("+", " ").split()
        try:
            i = [t.upper() for t in tok].index("XRA")
        except ValueError:
            continue
        # tok: event, begin, max, end, obs, q, XRA, loc, class, [integrated flux], [region]
        if i < 6 or len(tok) < i + 3:
            continue
        cls = tok[i + 2].upper()
        flux = flare_class_to_flux(cls)
        if flux is None:
            continue
        rest = tok[i + 3:]
        region = None
        if rest and re.fullmatch(r"\d{4,5}", rest[-1]):
            region = int(rest[-1])
        rows.append({
            "date": d,
            "event": tok[0],
            "begin": _hhmm(tok[1]),
            "peak": _hhmm(tok[2]),
            "end": _hhmm(tok[3]),
            "obs": tok[4].upper(),
            "cls": cls,
            "peak_flux": flux,
            "region": region,
        })
    return rows
