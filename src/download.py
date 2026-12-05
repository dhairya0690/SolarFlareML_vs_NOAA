"""
Download NOAA SWPC daily reports (1996-present) from the NCEI archive.

Products (one plain-text file per day):
  rsga   -> yyyymmddRSGA.txt    NOAA's official forecast  (benchmark)
  srs    -> yyyymmddSRS.txt     Solar Region Summary      (inputs)
  events -> yyyymmddevents.txt  Edited solar events       (flare labels)

Files are saved to  data/raw/<product>/<YYYY>/<filename>.
The script is polite (rate-limited, identifies itself) and resumable:
re-running it skips files that are already downloaded.

Examples:
  python src/download.py --start 2015-03-01 --end 2015-03-31     # quick test (1 month)
  python src/download.py                                         # everything, 1996 -> last month
  python src/download.py --products events --start 2024-01-01    # one product, from 2024
"""
from __future__ import annotations

import argparse
import csv
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import requests
from tqdm import tqdm

BASE = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/"
PRODUCTS = {
    "rsga":   ("reports_solar_geophysical_activity", re.compile(r"^(\d{8})RSGA\.txt$", re.I)),
    "srs":    ("solar_region_summaries",             re.compile(r"^(\d{8})SRS\.txt$", re.I)),
    "events": ("solar_event_reports",                re.compile(r"^(\d{8})events\.txt$", re.I)),
}
HEADERS = {"User-Agent": "ME597-student-project (University of Waterloo; flare forecast research)"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RateLimiter:
    """Allow at most `rate` requests per second across all threads."""

    def __init__(self, rate: float):
        self.interval = 1.0 / rate
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            if now < self.next_time:
                time.sleep(self.next_time - now)
            self.next_time = max(now, self.next_time) + self.interval


def get(session: requests.Session, limiter: RateLimiter, url: str, retries: int = 4) -> requests.Response | None:
    """GET with retries and exponential backoff. Returns None on 404 or final failure."""
    for attempt in range(retries):
        limiter.wait()
        try:
            r = session.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r
        except (requests.RequestException, requests.HTTPError):
            if attempt == retries - 1:
                return None
            time.sleep(2 ** attempt * 2)  # 2, 4, 8 s
    return None


def months_between(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def list_month(session, limiter, product: str, year: int, month: int) -> list[str]:
    """Return the file names NOAA has for one product and month."""
    folder, pattern = PRODUCTS[product]
    r = get(session, limiter, f"{BASE}{folder}/{year}/{month:02d}/")
    if r is None:
        return []
    names = re.findall(r'href="([^"/?]+)"', r.text)
    return sorted({n for n in names if pattern.match(n)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="1996-01-01", help="first day, YYYY-MM-DD (default 1996-01-01)")
    ap.add_argument("--end", default=None, help="last day, YYYY-MM-DD (default: today)")
    ap.add_argument("--products", nargs="+", choices=list(PRODUCTS), default=list(PRODUCTS))
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "raw"))
    ap.add_argument("--rate", type=float, default=5.0, help="max requests per second (default 5)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded, download nothing")
    args = ap.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else date.today()
    out_root = Path(args.data_dir)
    limiter = RateLimiter(args.rate)
    session = requests.Session()

    # 1) Build the to-do list from NOAA's monthly directory listings.
    todo: list[tuple[str, str, Path]] = []
    already = 0
    months = list(months_between(start, end))
    for product in args.products:
        folder, pattern = PRODUCTS[product]
        for y, m in tqdm(months, desc=f"listing {product}", unit="month"):
            for name in list_month(session, limiter, product, y, m):
                day = date.fromisoformat(f"{name[:4]}-{name[4:6]}-{name[6:8]}")
                if not (start <= day <= end):
                    continue
                dest = out_root / product / f"{y}" / name
                if dest.exists() and dest.stat().st_size > 0:
                    already += 1
                    continue
                todo.append((product, f"{BASE}{folder}/{y}/{m:02d}/{name}", dest))

    print(f"\nAlready downloaded: {already}   To download: {len(todo)}")
    if args.dry_run or not todo:
        return

    # 2) Download (resumable: write to .part, then rename).
    failures: list[tuple[str, str]] = []

    def fetch(item):
        product, url, dest = item
        r = get(session, limiter, url)
        if r is None or not r.content:
            return item, False
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(dest)
        return item, True

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, it) for it in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="downloading", unit="file"):
            (product, url, dest), ok = fut.result()
            if not ok:
                failures.append((product, url))

    # 3) Summary.
    print(f"\nDownloaded {len(todo) - len(failures)} files, {len(failures)} failed.")
    if failures:
        log = out_root / "download_failures.csv"
        with log.open("w", newline="") as f:
            csv.writer(f).writerows([("product", "url"), *failures])
        print(f"Failures listed in {log}. Re-run the same command to retry them.")
    for product in args.products:
        n = sum(1 for _ in (out_root / product).rglob("*.txt"))
        print(f"  {product:7s}: {n} files on disk")


if __name__ == "__main__":
    main()
