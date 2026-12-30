"""Validate the raw season files and report coverage.

Checks, per season: match count, duplicates, that every ordered pair of teams
meets exactly once, that each team plays 2*(n_teams-1) matches, and that the
sequence of seasons has no gaps. Every season except the latest must be
complete; the latest is the current season if it is incomplete.

Usage:
    python -m laliga_pipeline.validate --data-dir data [--report docs/DATA.md]
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .football_data import parse_csv, season_label, start_year_from_code
from .teams import canonical_team

# Bookmaker prefixes for 1X2 odds as documented in football-data's notes.txt.
BOOKMAKERS = [
    "B365", "BF", "BFD", "BFE", "BMGM", "BS", "BV", "BW", "CL", "GB", "IW", "LB",
    "PP", "PS", "SB", "SJ", "SKB", "SO", "SY", "VC", "WH", "1XB", "Max", "Avg",
    "BbMx", "BbAv",
]


def odds_columns(columns) -> dict[str, list[str]]:
    """Split 1X2 bookmaker prefixes into opening/pre-match and closing."""
    cols = set(columns)
    has = lambda p: {p + "H", p + "D", p + "A"} <= cols  # noqa: E731
    pre = [b for b in BOOKMAKERS if has(b)]
    closing = [b for b in BOOKMAKERS if has(b + "C")]
    return {"pre": pre, "closing": closing}


@dataclass
class SeasonReport:
    season: str
    file: str
    rows: int
    played: int
    teams: int
    expected_matches: int
    complete: bool
    problems: list[str] = field(default_factory=list)
    odds_pre: list[str] = field(default_factory=list)
    odds_closing: list[str] = field(default_factory=list)
    # Fraction of rows with all three closing prices, per closing bookmaker.
    closing_coverage: dict[str, float] = field(default_factory=dict)
    has_referee: bool = False
    has_xg: bool = False
    has_kickoff_time: bool = False


def check_season(df: pd.DataFrame, season: str, file: str) -> SeasonReport:
    problems = []
    home = df["HomeTeam"].map(canonical_team)
    away = df["AwayTeam"].map(canonical_team)
    teams = sorted(set(home) | set(away))
    n = len(teams)
    expected = n * (n - 1)
    played = int((df["FTHG"].notna() & df["FTAG"].notna()).sum())

    pairs = pd.Series(list(zip(home, away)))
    dup_pairs = pairs[pairs.duplicated()]
    if len(dup_pairs):
        problems.append(f"{len(dup_pairs)} duplicate home/away pairs, e.g. {dup_pairs.iloc[0]}")
    if (home == away).any():
        problems.append("a team plays itself")
    if df["Date"].isna().any():
        problems.append(f"{int(df['Date'].isna().sum())} rows without a date")
    if len(df) != played:
        problems.append(f"{len(df) - played} rows without a full-time score")

    complete = (len(df) == expected and played == expected and not len(dup_pairs) and n >= 18)
    if complete:
        per_team = pd.concat([home, away]).value_counts()
        if (per_team != 2 * (n - 1)).any():
            problems.append("uneven matches per team")
            complete = False

    oc = odds_columns(df.columns)
    coverage = {
        b: float(df[[b + "CH", b + "CD", b + "CA"]].notna().all(axis=1).mean())
        for b in oc["closing"]
    }
    return SeasonReport(
        season=season, file=file, rows=len(df), played=played, teams=n,
        expected_matches=expected, complete=complete, problems=problems,
        odds_pre=oc["pre"], odds_closing=oc["closing"], closing_coverage=coverage,
        has_referee="Referee" in df.columns and df["Referee"].notna().any(),
        has_xg={"HxG", "AxG"} <= set(df.columns),
        has_kickoff_time="Time" in df.columns,
    )


def validate(data_dir: Path) -> tuple[list[SeasonReport], list[str]]:
    """Return (per-season reports, fatal errors)."""
    files = sorted((Path(data_dir) / "raw").glob("SP1_*.csv"),
                   key=lambda p: start_year_from_code(p.stem.split("_")[1]))
    errors = []
    if not files:
        return [], [f"no SP1_*.csv files in {Path(data_dir) / 'raw'}"]
    years = [start_year_from_code(p.stem.split("_")[1]) for p in files]
    missing = sorted(set(range(years[0], years[-1] + 1)) - set(years))
    if missing:
        errors.append("missing seasons: " + ", ".join(season_label(y) for y in missing))

    reports = []
    for path, year in zip(files, years):
        df = parse_csv(path.read_bytes())
        r = check_season(df, season_label(year), f"raw/{path.name}")
        reports.append(r)
        is_latest = year == years[-1]
        if not r.complete and not is_latest:
            errors.append(f"{r.season} is incomplete ({r.played}/{r.expected_matches}): {r.problems}")
        if r.problems and (r.complete or not is_latest):
            errors.append(f"{r.season}: {r.problems}")
        if is_latest and not r.complete and r.problems:
            errors.append(f"{r.season} (current): {r.problems}")
    return reports, errors


def current_season(reports: list[SeasonReport]) -> str | None:
    """The latest season if it is still in progress, else None."""
    if reports and not reports[-1].complete:
        return reports[-1].season
    return None


def _fmt_closing(r: SeasonReport) -> str:
    out = []
    for b in r.odds_closing:
        c = r.closing_coverage.get(b, 0.0)
        out.append(b if c >= 0.995 else f"{b} ({c:.0%})")
    return ", ".join(out)


def markdown_report(reports: list[SeasonReport], errors: list[str]) -> str:
    lines = [
        "# Data coverage",
        "",
        "Generated by `python -m laliga_pipeline.validate --data-dir data --report docs/DATA.md`",
        "from the raw football-data.co.uk files in `data/raw/`. Do not edit by hand.",
        "",
        f"- Seasons: {reports[0].season} to {reports[-1].season} ({len(reports)} files)",
        f"- Completed seasons: {sum(r.complete for r in reports)}",
        f"- Current (in-progress) season: {current_season(reports) or 'none'}",
        f"- Played matches: {sum(r.played for r in reports)}",
        f"- Referee column present: {sum(r.has_referee for r in reports)} of {len(reports)} seasons",
        f"- Expected-goals columns (HxG/AxG): "
        + (", ".join(r.season for r in reports if r.has_xg) or "none"),
        f"- Validation errors: {len(errors)}",
        "",
    ]
    lines += [f"  - {e}" for e in errors]
    lines += [
        "| Season | Played | Teams | Complete | Closing 1X2 odds | Pre-match 1X2 odds |",
        "|---|---|---|---|---|---|",
    ]
    for r in reports:
        lines.append(
            f"| {r.season} | {r.played}/{r.expected_matches} | {r.teams} | "
            f"{'yes' if r.complete else 'no'} | {_fmt_closing(r) or '-'} | "
            f"{', '.join(r.odds_pre) or '-'} |"
        )
    lines += [
        "",
        "Closing odds use the `<book>C` prefix (e.g. `PSCH`, `PSCD`, `PSCA` for Pinnacle closing).",
        "A percentage after a bookmaker is the share of that season's matches with all three closing prices;",
        "no percentage means at least 99.5%.",
        "`Max`/`Avg` are the market maximum and average; `BbMx`/`BbAv` are the older BetBrain equivalents.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Validate football-data season files")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--report", type=Path, help="write a markdown coverage report here")
    a = p.parse_args(argv)
    reports, errors = validate(a.data_dir)
    md = markdown_report(reports, errors) if reports else ""
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(md)
    print(md)
    if errors:
        print("VALIDATION FAILED:\n" + "\n".join(errors), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
