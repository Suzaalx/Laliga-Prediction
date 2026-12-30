"""Data completeness, validation and downloader behaviour."""
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


# ---------------------------------------------------------------- real data

@pytest.fixture(scope="module")
def matches():
    from laliga_pipeline.loaders import load_all

    return load_all(DATA)


def _label(y):
    return f"{y}-{(y + 1) % 100:02d}"


def test_seasons_are_contiguous_from_2000_01(matches):
    seasons = sorted(matches["Season"].unique())
    first, last = int(seasons[0][:4]), int(seasons[-1][:4])
    assert seasons[0] == "2000-01"
    assert seasons == [_label(y) for y in range(first, last + 1)]


def test_2022_23_is_present_and_complete(matches):
    assert (matches["Season"] == "2022-23").sum() == 380


def test_2025_26_is_loaded(matches):
    assert (matches["Season"] == "2025-26").sum() > 0


def test_completed_seasons_have_380_unique_matches(matches):
    from laliga_pipeline.validate import current_season, validate

    reports, errors = validate(DATA)
    assert errors == []
    cur = current_season(reports)
    for season, g in matches.groupby("Season"):
        if season == cur:
            continue
        assert len(g) == 380, season
        assert not g.duplicated(["HomeTeam", "AwayTeam"]).any(), season
        per_team = pd.concat([g["HomeTeam"], g["AwayTeam"]]).value_counts()
        assert (per_team == 38).all(), season


def test_current_season_is_derived_from_data(matches):
    from laliga_pipeline.validate import current_season, validate

    reports, _ = validate(DATA)
    latest = sorted(matches["Season"].unique())[-1]
    cur = current_season(reports)
    # Either the latest season is in progress, or every season is complete.
    assert cur in (latest, None)
    if cur is not None:
        assert (matches["Season"] == cur).sum() < 380


def test_bookmaker_odds_are_kept(matches):
    """Pinnacle closing odds cover 2012-13 to 2024-25 (and half of 2025-26);
    the market-average closing price covers every season from 2019-20."""
    full = lambda d, b: d[[b + "CH", b + "CD", b + "CA"]].notna().all(axis=1).mean()  # noqa: E731
    for season, g in matches.groupby("Season"):
        if "2012-13" <= season <= "2024-25":
            assert full(g, "PS") > 0.99, season
        if season >= "2019-20":
            assert full(g, "Avg") == 1.0, season


def test_match_ids_are_unique(matches):
    assert matches["MatchId"].is_unique


def test_schema(matches):
    from laliga_pipeline.data_schema import MatchSchema

    MatchSchema.validate(matches)


def test_no_fabricated_fixture_or_season_files():
    tracked = subprocess.run(["git", "ls-files", "data"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.split()
    assert not [f for f in tracked if Path(f).name.startswith("upcoming-")]
    assert not [f for f in tracked if Path(f).name.startswith("season-")]


def test_upcoming_fixtures_empty_state(tmp_path):
    from laliga_pipeline.loaders import load_upcoming_fixtures

    df = load_upcoming_fixtures(tmp_path)
    assert df.empty and {"Date", "HomeTeam", "AwayTeam"} <= set(df.columns)


# ----------------------------------------------------------- referee claims

def test_no_referee_features_or_fields():
    files = subprocess.run(["git", "ls-files", "src", "backend/app", "frontend/src"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split()
    allowed = {"src/laliga_pipeline/football_data.py", "src/laliga_pipeline/validate.py"}
    offenders = []
    for f in files:
        if f in allowed or not f.endswith((".py", ".ts", ".tsx")):
            continue
        if "referee" in (ROOT / f).read_text(errors="ignore").lower():
            offenders.append(f)
    assert offenders == []


def test_source_has_no_referee_data():
    from laliga_pipeline.validate import validate

    reports, _ = validate(DATA)
    assert not any(r.has_referee for r in reports)


# --------------------------------------------------------------- parsing

def test_parse_tolerates_empty_trailing_fields():
    from laliga_pipeline.football_data import parse_csv

    raw = b"\xef\xbb\xbfDiv,Date,HomeTeam,AwayTeam,FTHG,FTAG,\nSP1,01/09/00,Barcelona,Malaga,2,1,,\n\n"
    df = parse_csv(raw)
    assert len(df) == 1 and df.loc[0, "FTHG"] == 2


def test_parse_rejects_extra_nonempty_fields():
    from laliga_pipeline.football_data import parse_csv

    raw = b"Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nSP1,01/09/00,Barcelona,Malaga,2,1,7\n"
    with pytest.raises(ValueError):
        parse_csv(raw)


def test_parse_rejects_html():
    from laliga_pipeline.football_data import parse_csv

    with pytest.raises(ValueError):
        parse_csv(b"<!DOCTYPE html><html></html>")


# ------------------------------------------------------------- downloader

def _season_csv(teams, played=True):
    lines = ["Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,PSH,PSD,PSA"]
    for h in teams:
        for a in teams:
            if h != a:
                lines.append(f"SP1,01/09/20,{h},{a},{'1,0,H' if played else ',,'},2.0,3.0,4.0")
    return ("\n".join(lines) + "\n").encode()


class FakeServer:
    def __init__(self, seasons):
        self.seasons = seasons  # code -> bytes
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        if url.endswith("fixtures.csv"):
            return b"Div,Date,Time,HomeTeam,AwayTeam\nE0,01/01/27,15:00,Arsenal,Chelsea\n"
        code = url.split("/")[-2]
        return self.seasons.get(code)


def test_downloader_is_idempotent_and_stops_at_missing_season(tmp_path):
    from laliga_pipeline.football_data import download

    teams = ["Barcelona", "Real Madrid", "Sevilla"]
    srv = FakeServer({"2021": _season_csv(teams), "2122": _season_csv(teams)})
    first = download(tmp_path, first_start_year=2020, fetch=srv)
    assert sorted(first["seasons"]) == ["2020-21", "2021-22"]
    assert "SP1_2021.csv" in first["changed"]
    manifest = (tmp_path / "raw" / "MANIFEST.json").read_bytes()

    srv.calls.clear()
    second = download(tmp_path, first_start_year=2020, fetch=srv)
    assert second["changed"] == []
    assert (tmp_path / "raw" / "MANIFEST.json").read_bytes() == manifest
    # The completed earlier season is not fetched again; the latest is
    # re-checked, then the next season is probed and found missing.
    fetched = [u.split("/")[-2] for u in srv.calls if not u.endswith("fixtures.csv")]
    assert fetched == ["2122", "2223"]


def test_downloader_picks_up_new_season_and_updates(tmp_path):
    from laliga_pipeline.football_data import download

    teams = ["Barcelona", "Real Madrid", "Sevilla"]
    srv = FakeServer({"2021": _season_csv(teams)})
    download(tmp_path, first_start_year=2020, fetch=srv)
    srv.seasons["2122"] = _season_csv(teams)
    res = download(tmp_path, first_start_year=2020, fetch=srv)
    assert res["changed"] == ["SP1_2122.csv", "MANIFEST.json"]
    m = json.loads((tmp_path / "raw" / "MANIFEST.json").read_text())
    assert sorted(m["seasons"]) == ["2020-21", "2021-22"]


def test_downloader_keeps_only_spanish_fixtures(tmp_path):
    from laliga_pipeline.football_data import download
    from laliga_pipeline.loaders import load_upcoming_fixtures

    srv = FakeServer({"2021": _season_csv(["Barcelona", "Sevilla"])})
    download(tmp_path, first_start_year=2020, fetch=srv)
    assert load_upcoming_fixtures(tmp_path).empty


# --------------------------------------------------------------- validator

def _write(tmp_path, code, content):
    (tmp_path / "raw").mkdir(exist_ok=True)
    (tmp_path / "raw" / f"SP1_{code}.csv").write_bytes(content)


TWENTY = ["Alaves", "Almeria", "Ath Bilbao", "Ath Madrid", "Barcelona", "Betis", "Cadiz",
          "Celta", "Eibar", "Elche", "Espanol", "Getafe", "Girona", "Granada", "Leganes",
          "Levante", "Mallorca", "Osasuna", "Real Madrid", "Sevilla"]


def test_validator_flags_gap_duplicate_and_incomplete(tmp_path):
    from laliga_pipeline.validate import validate

    full = _season_csv(TWENTY)
    _write(tmp_path, "1819", full)
    _write(tmp_path, "2021", full)  # 2019-20 missing
    reports, errors = validate(tmp_path)
    assert any("missing seasons: 2019-20" in e for e in errors)

    lines = full.decode().splitlines()
    _write(tmp_path, "1920", ("\n".join(lines + [lines[1]]) + "\n").encode())  # duplicate
    _, errors = validate(tmp_path)
    assert any("2019-20" in e and "duplicate" in e for e in errors)

    _write(tmp_path, "1920", ("\n".join(lines[:-5]) + "\n").encode())  # short, not latest
    _, errors = validate(tmp_path)
    assert any("2019-20 is incomplete" in e for e in errors)


def test_validator_accepts_incomplete_latest_season(tmp_path):
    from laliga_pipeline.validate import current_season, validate

    full = _season_csv(TWENTY)
    _write(tmp_path, "1920", full)
    lines = full.decode().splitlines()
    _write(tmp_path, "2021", ("\n".join(lines[:101]) + "\n").encode())
    reports, errors = validate(tmp_path)
    assert errors == []
    assert current_season(reports) == "2020-21"


def test_odds_column_detection():
    from laliga_pipeline.validate import odds_columns

    cols = ["VCH", "VCD", "VCA", "PSCH", "PSCD", "PSCA", "B365H", "B365D", "B365A", "AvgCH"]
    oc = odds_columns(cols)
    assert oc["pre"] == ["B365", "VC"]
    assert oc["closing"] == ["PS"]
