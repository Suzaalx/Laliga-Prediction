"""Canonical team IDs.

Every club has one ID (a lowercase slug). All spellings seen in the data, plus
common full names, map to that ID. An unknown name raises UnknownTeamError:
silently inventing a new team would split one club's history in two.

To add a club, add it to TEAMS and list every spelling in its alias tuple.
"""
from __future__ import annotations

import re
import unicodedata

# id -> (display name, aliases). Aliases are matched after normalisation
# (accents stripped, lowercase, punctuation removed, whitespace collapsed).
_TABLE: dict[str, tuple[str, tuple[str, ...]]] = {
    "alaves": ("Deportivo Alavés", ("alaves", "deportivo alaves", "d alaves")),
    "albacete": ("Albacete", ("albacete", "albacete balompie")),
    "almeria": ("Almería", ("almeria", "ud almeria")),
    "athletic-bilbao": ("Athletic Club", ("ath bilbao", "athletic bilbao", "athletic club", "athletic")),
    "atletico-madrid": ("Atlético Madrid", ("ath madrid", "atletico madrid", "atletico de madrid", "atletico", "club atletico de madrid")),
    "barcelona": ("Barcelona", ("barcelona", "fc barcelona", "barca")),
    "betis": ("Real Betis", ("betis", "real betis", "real betis balompie")),
    "cadiz": ("Cádiz", ("cadiz", "cadiz cf")),
    "celta-vigo": ("Celta Vigo", ("celta", "celta vigo", "celta de vigo", "rc celta")),
    "cordoba": ("Córdoba", ("cordoba", "cordoba cf")),
    "eibar": ("Eibar", ("eibar", "sd eibar")),
    "elche": ("Elche", ("elche", "elche cf")),
    "espanyol": ("Espanyol", ("espanol", "espanyol", "rcd espanyol", "espanyol barcelona", "e/spanol")),
    "getafe": ("Getafe", ("getafe", "getafe cf")),
    "gimnastic": ("Gimnàstic", ("gimnastic", "gimnastic de tarragona", "nastic")),
    "girona": ("Girona", ("girona", "girona fc")),
    "granada": ("Granada", ("granada", "granada cf")),
    "hercules": ("Hércules", ("hercules", "hercules cf")),
    "huesca": ("Huesca", ("huesca", "sd huesca")),
    "deportivo-la-coruna": ("Deportivo La Coruña", ("la coruna", "deportivo la coruna", "deportivo", "rc deportivo")),
    "las-palmas": ("Las Palmas", ("las palmas", "ud las palmas")),
    "leganes": ("Leganés", ("leganes", "cd leganes")),
    "levante": ("Levante", ("levante", "levante ud")),
    "malaga": ("Málaga", ("malaga", "malaga cf")),
    "mallorca": ("Mallorca", ("mallorca", "rcd mallorca")),
    "murcia": ("Real Murcia", ("murcia", "real murcia")),
    "numancia": ("Numancia", ("numancia", "cd numancia")),
    "osasuna": ("Osasuna", ("osasuna", "ca osasuna")),
    "oviedo": ("Real Oviedo", ("oviedo", "real oviedo")),
    "real-madrid": ("Real Madrid", ("real madrid", "real madrid cf")),
    "recreativo": ("Recreativo", ("recreativo", "recreativo huelva", "recreativo de huelva")),
    "racing-santander": ("Racing Santander", ("santander", "racing santander", "racing")),
    "sevilla": ("Sevilla", ("sevilla", "sevilla fc")),
    "real-sociedad": ("Real Sociedad", ("sociedad", "real sociedad")),
    "sporting-gijon": ("Sporting Gijón", ("sp gijon", "sporting gijon", "sporting")),
    "tenerife": ("Tenerife", ("tenerife", "cd tenerife")),
    "valencia": ("Valencia", ("valencia", "valencia cf")),
    "valladolid": ("Real Valladolid", ("valladolid", "real valladolid")),
    "rayo-vallecano": ("Rayo Vallecano", ("vallecano", "rayo vallecano", "rayo")),
    "villarreal": ("Villarreal", ("villarreal", "villarreal cf")),
    "xerez": ("Xerez", ("xerez", "xerez cd")),
    "zaragoza": ("Real Zaragoza", ("zaragoza", "real zaragoza")),
}

TEAMS: dict[str, str] = {tid: display for tid, (display, _) in _TABLE.items()}


class UnknownTeamError(ValueError):
    """Raised for a team name that is not in the canonical table."""


def _normalise(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-zA-Z0-9\s/]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def _build_aliases() -> dict[str, str]:
    out: dict[str, str] = {}
    for tid, (display, aliases) in _TABLE.items():
        for a in (tid.replace("-", " "), display, *aliases):
            key = _normalise(a)
            if key in out and out[key] != tid:
                raise RuntimeError(f"alias {a!r} maps to both {out[key]} and {tid}")
            out[key] = tid
    return out


ALIASES: dict[str, str] = _build_aliases()


def canonical_team(name: object) -> str:
    """Return the canonical ID for a team name, or raise UnknownTeamError."""
    if not isinstance(name, str) or not name.strip():
        raise UnknownTeamError(f"empty or non-string team name: {name!r}")
    if name in TEAMS:
        return name
    try:
        return ALIASES[_normalise(name)]
    except KeyError:
        raise UnknownTeamError(
            f"unknown team name {name!r}; add it to laliga_pipeline/teams.py"
        ) from None


def display_name(team_id: str) -> str:
    try:
        return TEAMS[team_id]
    except KeyError:
        raise UnknownTeamError(f"unknown team id {team_id!r}") from None
