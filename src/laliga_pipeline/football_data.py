"""Download and parse La Liga (SP1) season files from football-data.co.uk.

Source: https://www.football-data.co.uk/mmz4281/<code>/SP1.csv where <code> is
the two-digit start and end year, e.g. 2223 for 2022-23. Files are stored
byte-for-byte under data/raw/ so that every bookmaker column is kept.

Running the downloader twice gives the same files. A season is re-downloaded
only while it is the latest season available locally (it may still be in
progress); earlier seasons are fetched once. Probing stops at the first season
the server does not have, so the current season comes from the source, not from
a hardcoded year.

Usage:
    python -m laliga_pipeline.football_data --data-dir data
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/SP1.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
FIRST_START_YEAR = 2000
USER_AGENT = "laliga-prediction-data-fetch"


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def start_year_from_code(code: str) -> int:
    yy = int(code[:2])
    return 2000 + yy if yy < 90 else 1900 + yy


def raw_path(data_dir: Path, start_year: int) -> Path:
    return Path(data_dir) / "raw" / f"SP1_{season_code(start_year)}.csv"


def parse_csv(content: bytes) -> pd.DataFrame:
    """Parse a football-data CSV.

    Handles the BOM, latin-1 in some old files, blank trailing lines, and rows
    with extra *empty* trailing fields. A row with extra non-empty fields is an
    error rather than being silently shifted.
    """
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise ValueError("empty file")
    header = rows[0]
    while header and header[-1] == "":
        header.pop()
    if "HomeTeam" not in header or "AwayTeam" not in header:
        raise ValueError(f"not a football-data results file; header={header[:8]}")
    width = len(header)
    out = []
    for i, r in enumerate(rows[1:], start=2):
        if not any(c.strip() for c in r):
            continue
        if len(r) > width:
            if any(c.strip() for c in r[width:]):
                raise ValueError(f"line {i}: {len(r)} fields, header has {width}")
            r = r[:width]
        out.append(r + [""] * (width - len(r)))
    df = pd.DataFrame(out, columns=header).replace("", pd.NA)
    for c in df.columns:
        if c in ("Div", "Date", "Time", "HomeTeam", "AwayTeam", "FTR", "HTR", "Referee"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _fetch(url: str, retries: int = 3) -> bytes | None:
    """Return the body, or None if the server says the file does not exist."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == retries - 1:
                raise
        except urllib.error.URLError:
            if attempt == retries - 1:
                raise
        time.sleep(2 ** attempt)
    return None


def _is_results_csv(content: bytes) -> bool:
    try:
        df = parse_csv(content)
    except (ValueError, UnicodeDecodeError):
        return False
    return len(df) > 0


def _write_if_changed(path: Path, content: bytes) -> bool:
    if path.exists() and path.read_bytes() == content:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)
    return True


def download(data_dir: Path, first_start_year: int = FIRST_START_YEAR,
             fetch=_fetch, include_fixtures: bool = True) -> dict:
    """Download every available SP1 season. Returns {"seasons": {...}, "changed": [...]}."""
    data_dir = Path(data_dir)
    local_years = sorted(
        start_year_from_code(p.stem.split("_")[1])
        for p in (data_dir / "raw").glob("SP1_*.csv")
    )
    latest_local = local_years[-1] if local_years else None
    changed, seasons = [], {}
    year = first_start_year
    while True:
        path = raw_path(data_dir, year)
        frozen = path.exists() and latest_local is not None and year < latest_local
        if frozen:
            content = path.read_bytes()
        else:
            url = BASE_URL.format(code=season_code(year))
            content = fetch(url)
            if content is None or not _is_results_csv(content):
                log.info("no file for %s at %s; stopping", season_label(year), url)
                break
            if _write_if_changed(path, content):
                changed.append(path.name)
        seasons[season_label(year)] = {
            "file": f"raw/{path.name}",
            "url": BASE_URL.format(code=season_code(year)),
            "sha256": hashlib.sha256(content).hexdigest(),
            "rows": int(len(parse_csv(content))),
        }
        year += 1

    manifest = {"source": "https://www.football-data.co.uk/", "seasons": seasons}
    if include_fixtures:
        content = fetch(FIXTURES_URL)
        if content is not None:
            fx = parse_csv(content)
            fx = fx[fx["Div"] == "SP1"]
            buf = io.StringIO()
            fx.to_csv(buf, index=False)
            fx_bytes = buf.getvalue().encode("utf-8")
            if _write_if_changed(data_dir / "raw" / "fixtures_SP1.csv", fx_bytes):
                changed.append("fixtures_SP1.csv")
            manifest["fixtures"] = {
                "file": "raw/fixtures_SP1.csv",
                "url": FIXTURES_URL,
                "sha256": hashlib.sha256(fx_bytes).hexdigest(),
                "rows": int(len(fx)),
            }
    m_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    if _write_if_changed(data_dir / "raw" / "MANIFEST.json", m_bytes):
        changed.append("MANIFEST.json")
    return {"seasons": seasons, "changed": changed}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--no-fixtures", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    res = download(a.data_dir, include_fixtures=not a.no_fixtures)
    print(f"{len(res['seasons'])} seasons; changed: {', '.join(res['changed']) or 'nothing'}")


if __name__ == "__main__":
    main()
