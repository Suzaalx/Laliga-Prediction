"""Sequential pre-match ratings and schedule features.

Everything here is computed match by match in date order; the value attached to
a match uses only matches before it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _pi_expected_gd(r: np.ndarray | float, b: float = 10.0, c: float = 3.0):
    return np.sign(r) * (b ** (np.abs(r) / c) - 1.0)


def pi_ratings(matches: pd.DataFrame, lam: float = 0.035, gamma: float = 0.7) -> pd.DataFrame:
    """Pi-ratings (Constantinou & Fenton, 2013), pre-match.

    Each team has a home and an away rating. Entering teams start at the mean
    ratings of the teams that left after the previous season (0 in the first).
    Returns pi_home (home team's home rating), pi_away (away team's away
    rating) and pi_gd (expected goal difference) aligned to matches.index.
    """
    home_r: dict[str, float] = {}
    away_r: dict[str, float] = {}
    prev_teams: set[str] = set()
    out = np.empty((len(matches), 3))
    seasons = matches["Season"].values
    homes, aways = matches["HomeTeam"].values, matches["AwayTeam"].values
    gd = (matches["FTHG"] - matches["FTAG"]).values
    current = None
    for i in range(len(matches)):
        if seasons[i] != current:
            current = seasons[i]
            teams = set(homes[seasons == current]) | set(aways[seasons == current])
            left = prev_teams - teams
            eh = float(np.mean([home_r[t] for t in left])) if left else 0.0
            ea = float(np.mean([away_r[t] for t in left])) if left else 0.0
            for t in teams - prev_teams:
                home_r[t], away_r[t] = eh, ea
            prev_teams = teams
        h, a = homes[i], aways[i]
        rh, ra = home_r[h], away_r[a]
        pred = _pi_expected_gd(rh) - _pi_expected_gd(ra)
        out[i] = (rh, ra, pred)
        err = abs(gd[i] - pred)
        psi = 3.0 * np.log10(1.0 + err)
        psi_h = psi if gd[i] > pred else -psi
        dh, da = psi_h * lam, -psi_h * lam
        home_r[h] = rh + dh
        away_r[h] = away_r[h] + dh * gamma
        away_r[a] = ra + da
        home_r[a] = home_r[a] + da * gamma
    return pd.DataFrame(out, columns=["pi_home", "pi_away", "pi_gd"], index=matches.index)


def rest_features(matches: pd.DataFrame, cap_days: int = 14) -> pd.DataFrame:
    """Days since each team's previous league match and league matches in the last 14 days.

    Only league matches are in the data, so cup and European fixtures are
    invisible: this understates congestion for clubs in those competitions.
    Rest is capped at cap_days (and is cap_days for a season's first match).
    """
    rows = []
    for side, col in (("home", "HomeTeam"), ("away", "AwayTeam")):
        rows.append(pd.DataFrame({"idx": matches.index, "Date": matches["Date"].values,
                                  "team": matches[col].values, "side": side}))
    long = pd.concat(rows, ignore_index=True).sort_values(["Date", "idx"], kind="stable")
    long["rest"] = long.groupby("team")["Date"].diff().dt.days.clip(upper=cap_days).fillna(cap_days)
    counts = []
    for team, g in long.groupby("team", sort=False):
        d = g["Date"].values.astype("datetime64[D]").astype(np.int64)
        left = np.searchsorted(d, d - 14, side="left")
        counts.append(pd.Series(np.arange(len(d)) - left, index=g.index))
    long["n14"] = pd.concat(counts)
    w = long.pivot(index="idx", columns="side", values=["rest", "n14"])
    out = pd.DataFrame({"rest_home": w[("rest", "home")], "rest_away": w[("rest", "away")],
                        "n14_home": w[("n14", "home")], "n14_away": w[("n14", "away")]})
    out["rest_diff"] = out["rest_home"] - out["rest_away"]
    return out.loc[matches.index]
