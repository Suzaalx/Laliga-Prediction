"""One canonical team ID per club; unknown names fail loudly."""
from pathlib import Path

import pytest

from laliga_pipeline.teams import TEAMS, UnknownTeamError, canonical_team, display_name

DATA = Path(__file__).resolve().parents[1] / "data"


def _raw_names():
    names = set()
    from laliga_pipeline.football_data import parse_csv

    for f in sorted((DATA / "raw").glob("SP1_*.csv")):
        df = parse_csv(f.read_bytes())
        for col in ("HomeTeam", "AwayTeam"):
            if col in df:
                names.update(df[col].dropna().astype(str))
    return names


def test_every_name_in_the_data_resolves():
    names = _raw_names()
    assert names, "no data files found"
    unresolved = []
    for n in names:
        try:
            assert canonical_team(n) in TEAMS
        except UnknownTeamError:
            unresolved.append(n)
    assert not unresolved


@pytest.mark.parametrize(
    "aliases",
    [
        ["Espanol", "Espanyol", "RCD Espanyol", "espanyol barcelona"],
        ["Ath Madrid", "Atletico Madrid", "Atlético de Madrid", "Atlético Madrid"],
        ["Ath Bilbao", "Athletic Bilbao", "Athletic Club"],
        ["Sociedad", "Real Sociedad"],
        ["Leganes", "CD Leganés", "Leganés"],
        ["Betis", "Real Betis"],
        ["Celta", "Celta Vigo", "Celta de Vigo"],
        ["La Coruna", "Deportivo La Coruña", "Deportivo"],
        ["Sp Gijon", "Sporting Gijón"],
        ["Santander", "Racing Santander"],
        ["Vallecano", "Rayo Vallecano"],
        ["Alaves", "Deportivo Alavés"],
        ["Barcelona", "FC Barcelona"],
    ],
)
def test_aliases_share_one_id(aliases):
    ids = {canonical_team(a) for a in aliases}
    assert len(ids) == 1


def test_distinct_clubs_stay_distinct():
    assert canonical_team("Real Madrid") != canonical_team("Ath Madrid")
    assert canonical_team("Espanol") != canonical_team("Barcelona")
    assert canonical_team("Real Sociedad") != canonical_team("Real Betis")


@pytest.mark.parametrize("bad", ["Manchester United", "", "   ", None, "Real"])
def test_unknown_name_raises(bad):
    with pytest.raises(UnknownTeamError):
        canonical_team(bad)


def test_display_names_exist_for_every_id():
    for tid in TEAMS:
        assert display_name(tid)


def test_loader_produces_only_canonical_ids():
    from laliga_pipeline.loaders import load_all

    df = load_all(DATA)
    assert set(df["HomeTeam"]) | set(df["AwayTeam"]) <= set(TEAMS)
