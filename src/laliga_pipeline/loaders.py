"""Load the raw football-data.co.uk files into one validated match table.

Seasons come from the file name (SP1_2223.csv -> 2022-23), not from dates or a
hardcoded list. Team names are mapped to canonical IDs (laliga_pipeline.teams).
All bookmaker columns are kept.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .football_data import parse_csv, season_label, start_year_from_code
from .teams import canonical_team
from .validate import validate

REQUIRED = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]


def _parse_dates(s: pd.Series) -> pd.Series:
    # football-data uses dd/mm/yy in old files and dd/mm/yyyy in newer ones.
    out = pd.to_datetime(s, dayfirst=True, format="mixed", errors="coerce")
    if out.isna().any():
        bad = s[out.isna()].head(3).tolist()
        raise ValueError(f"unparseable dates: {bad}")
    return out


def _season_files(data_dir: Path) -> list[tuple[int, Path]]:
    raw = Path(data_dir) / "raw"
    files = [(start_year_from_code(p.stem.split("_")[1]), p) for p in raw.glob("SP1_*.csv")]
    if not files:
        raise FileNotFoundError(
            f"no SP1_*.csv files in {raw.resolve()}; run "
            "`python -m laliga_pipeline.football_data --data-dir {data_dir}`"
        )
    return sorted(files)


def _prepare(df: pd.DataFrame, season: str | None) -> pd.DataFrame:
    df = df.copy()
    df["Date"] = _parse_dates(df["Date"])
    if "Time" in df.columns:
        # Kick-off times are UK local time per football-data's notes.
        t = pd.to_timedelta(df["Time"].fillna("").astype(str) + ":00", errors="coerce")
        df["KickOff"] = df["Date"] + t
    else:
        df["KickOff"] = pd.NaT
    df["HomeTeam"] = df["HomeTeam"].map(canonical_team)
    df["AwayTeam"] = df["AwayTeam"].map(canonical_team)
    if season is not None:
        df["Season"] = season
    return df


def load_all(data_dir: Path, check: bool = True) -> pd.DataFrame:
    """All played matches, sorted by date then kick-off time.

    With check=True the season files are validated first (counts, duplicates,
    gaps) and a ValueError is raised on any problem.
    """
    data_dir = Path(data_dir)
    if check:
        _, errors = validate(data_dir)
        if errors:
            raise ValueError("data validation failed:\n" + "\n".join(errors))
    parts = []
    for year, path in _season_files(data_dir):
        df = parse_csv(path.read_bytes())
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        df = df[df["FTHG"].notna() & df["FTAG"].notna()]
        if df.empty:
            continue
        df = _prepare(df, season_label(year))
        df["FTHG"] = df["FTHG"].astype(int)
        df["FTAG"] = df["FTAG"].astype(int)
        derived = pd.Series(["H" if h > a else "A" if h < a else "D"
                             for h, a in zip(df["FTHG"], df["FTAG"])], index=df.index)
        if "FTR" in df.columns:
            wrong = df["FTR"].notna() & (df["FTR"] != derived)
            if wrong.any():
                raise ValueError(f"{path.name}: FTR disagrees with the score in {int(wrong.sum())} rows")
        df["FTR"] = derived
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["Date", "KickOff", "HomeTeam"], na_position="first",
                          kind="stable").reset_index(drop=True)
    out["MatchId"] = out["Season"] + ":" + out["HomeTeam"] + ":" + out["AwayTeam"]
    if out["MatchId"].duplicated().any():
        raise ValueError("duplicate matches across files")
    return out


def load_upcoming_fixtures(data_dir: Path) -> pd.DataFrame:
    """Published upcoming SP1 fixtures from data/raw/fixtures_SP1.csv.

    Returns an empty frame (with the usual columns) when none are published,
    e.g. during the winter break or between seasons.
    """
    path = Path(data_dir) / "raw" / "fixtures_SP1.csv"
    cols = ["Date", "KickOff", "HomeTeam", "AwayTeam"]
    if not path.exists():
        return pd.DataFrame(columns=cols)
    df = parse_csv(path.read_bytes())
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = _prepare(df, None)
    return df.sort_values(["Date", "KickOff"], kind="stable").reset_index(drop=True)
