"""Run with:  pytest -q   (from the project folder)"""
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from parsers import flare_class_to_flux, parse_events, parse_rsga, parse_srs, srs_returning_regions  # noqa: E402

FX = ROOT / "tests" / "fixtures"


def test_rsga_1999_uppercase():
    r = parse_rsga(FX / "19990615RSGA.txt")
    assert r["issue_date"] == date(1999, 6, 15)
    assert (r["pM_d1"], r["pM_d2"], r["pM_d3"]) == (30, 30, 30)
    assert (r["pX_d1"], r["pX_d2"], r["pX_d3"]) == (5, 5, 5)
    assert (r["f107_obs"], r["f107_90d"]) == (159, 136)
    assert (r["f107_pred_d1"], r["f107_pred_d2"], r["f107_pred_d3"]) == (155, 150, 150)


def test_srs_1999_uppercase():
    regions = parse_srs(FX / "19990615SRS.txt")
    assert len(regions) == 11  # plage-only regions (Section IA) are excluded
    first = regions[0]
    assert first["region"] == 8569 and first["valid_date"] == date(1999, 6, 14)
    assert (first["lat"], first["cmd"], first["area"]) == (19, 59, 370)
    assert first["mcintosh"] == "EAC" and first["mag_type"] == "BETA-GAMMA"
    east = [r for r in regions if r["region"] == 8585][0]
    assert east["cmd"] == -54  # east of central meridian is negative
    assert srs_returning_regions(FX / "19990615SRS.txt") == 2


def test_events_1999_only_xra():
    ev = parse_events(FX / "19990615events.txt")
    assert [e["cls"] for e in ev] == ["C1.0", "C1.2"]  # FLA/DSF lines ignored
    assert ev[0]["region"] == 8583 and ev[1]["region"] is None
    assert (ev[1]["begin"], ev[1]["peak"], ev[1]["end"]) == (1103, 1114, 1150)


def test_flare_class_to_flux():
    assert flare_class_to_flux("C1.0") == 1e-6
    assert abs(flare_class_to_flux("M2.3") - 2.3e-5) < 1e-12
    assert abs(flare_class_to_flux("X10") - 1e-3) < 1e-12
    assert flare_class_to_flux("////") is None
