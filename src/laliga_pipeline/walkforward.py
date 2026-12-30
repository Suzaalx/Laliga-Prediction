"""Walk-forward evaluation: refit every week on past matches only.

football-data has no round number, so a "matchweek" is a calendar week
(Monday to Sunday). Every match in a week is predicted by a forecaster fitted on
matches dated strictly before that week's first match. Midweek and weekend
rounds in the same week are therefore predicted from the same, earlier fit:
slightly stale, never leaky.

Evaluation windows (by season):
    tuning-free burn-in   2000-01 .. 2011-12  (history only; Elo constants tuned
                                               on 2005-06 .. 2011-12)
    VALIDATION            2012-13 .. 2020-21  (all model choices are made here)
    TEST                  2021-22 .. latest   (sealed until the final model is fixed)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from .baselines import OrderedLogit, elo_ratings, frequency_probs, market_probs
from .dc_model import expected_goals, fit_dc_enhanced, outcome_probs, score_matrix

WINDOWS = {
    "elo_tuning": ("2005-06", "2011-12"),
    "validation": ("2012-13", "2020-21"),
    "test": ("2021-22", "9999-99"),
}


def in_window(matches: pd.DataFrame, window: str) -> pd.Series:
    lo, hi = WINDOWS[window]
    return (matches["Season"] >= lo) & (matches["Season"] <= hi)


def week_id(dates: pd.Series) -> pd.Series:
    return dates.dt.to_period("W-SUN").astype(str)


class Forecaster(Protocol):
    name: str

    def predict(self, train: pd.DataFrame, block: pd.DataFrame) -> np.ndarray: ...


def season_teams(matches: pd.DataFrame) -> dict[str, set]:
    """Participants per season. A season's teams are known before it starts."""
    return {s: set(g["HomeTeam"]) | set(g["AwayTeam"]) for s, g in matches.groupby("Season")}


@dataclass
class DixonColes:
    """Dixon-Coles refitted each week.

    new_teams controls teams with too few matches in the training window:
      "skip"    - no forecast (match excluded)
      "average" - attack = defence = 0, i.e. an average team
      "prior"   - newly promoted teams are fitted with a penalty pulling them
                  towards the mean strength of the teams they replace (from the
                  previous week's fit), with strength prior_weight.
    """
    xi: float = 0.0019
    regularization: float = 0.0
    min_matches_per_team: int = 10
    train_days: int = 5 * 365
    new_teams: str = "skip"
    prior_weight: float = 0.0
    teams_by_season: dict | None = None
    name: str = "dixon_coles"
    _prev: dict | None = field(default=None, repr=False)

    def _prior(self, season: str, t: pd.DataFrame) -> dict:
        seasons = sorted(self.teams_by_season)
        i = seasons.index(season)
        if i == 0:
            return {}
        cur, prev = self.teams_by_season[season], self.teams_by_season[seasons[i - 1]]
        promoted, relegated = cur - prev, prev - cur
        ref = self._prev
        if ref is None or not all(f"attack_{x}" in ref for x in relegated):
            ref = fit_dc_enhanced(t, xi=self.xi, regularization=self.regularization,
                                  min_matches_per_team=self.min_matches_per_team)
        rel = [x for x in relegated if f"attack_{x}" in ref]
        if not rel:
            return {}
        centre = (float(np.mean([ref[f"attack_{x}"] for x in rel])),
                  float(np.mean([ref[f"defense_{x}"] for x in rel])))
        return {x: centre for x in promoted}

    def fit(self, train, start, season):
        t = train[train["Date"] >= start - pd.Timedelta(days=self.train_days)]
        prior = self._prior(season, t) if self.new_teams == "prior" else None
        params = fit_dc_enhanced(t, xi=self.xi, regularization=self.regularization,
                                 min_matches_per_team=self.min_matches_per_team, init=self._prev,
                                 prior=prior, prior_weight=self.prior_weight)
        self._prev = params
        return params

    def predict(self, train, block):
        params = self.fit(train, block["Date"].min(), block["Season"].iloc[0])
        out = np.full((len(block), 3), np.nan)
        for i, (h, a) in enumerate(zip(block["HomeTeam"], block["AwayTeam"])):
            if self.new_teams == "average":
                p = dict(params)
                for x in (h, a):
                    p.setdefault(f"attack_{x}", 0.0)
                    p.setdefault(f"defense_{x}", 0.0)
            else:
                p = params
            try:
                lh, la = expected_goals(p, h, a)
            except ValueError:
                continue  # a team without fitted parameters
            out[i] = outcome_probs(score_matrix(lh, la, params["rho"]))
        return out


@dataclass
class Frequency:
    name: str = "frequency"

    def predict(self, train, block):
        return np.tile(frequency_probs(train), (len(block), 1))


@dataclass
class Elo:
    ratings: pd.DataFrame
    home_adv: float
    train_days: int = 5 * 365
    name: str = "elo"

    def predict(self, train, block):
        start = block["Date"].min()
        t = train[train["Date"] >= start - pd.Timedelta(days=self.train_days)]
        x = self._diff(t)
        y = t["FTR"].map({"H": 0, "D": 1, "A": 2}).values
        return OrderedLogit().fit(x, y).predict(self._diff(block))

    def _diff(self, df):
        r = self.ratings.loc[df.index]
        return (r["elo_home"] + self.home_adv - r["elo_away"]).values


@dataclass
class Market:
    name: str = "market"

    def predict(self, train, block):
        return market_probs(block)[0]


def walk_forward(matches: pd.DataFrame, mask: pd.Series, forecasters: list) -> dict:
    """Run every forecaster over the weeks in `mask`.

    Returns {name: DataFrame[MatchId, Season, Date, week, pH, pD, pA, y]} plus
    per-forecaster wall time under '_seconds'.
    """
    weeks = week_id(matches["Date"])
    target = matches[mask]
    order = target.groupby(weeks[mask], sort=False)["Date"].min().sort_values().index
    preds = {f.name: [] for f in forecasters}
    seconds = {f.name: 0.0 for f in forecasters}
    for wk in order:
        block = target[weeks[mask] == wk]
        train = matches[matches["Date"] < block["Date"].min()]
        for f in forecasters:
            t0 = time.perf_counter()
            p = f.predict(train, block)
            seconds[f.name] += time.perf_counter() - t0
            preds[f.name].append(pd.DataFrame({
                "MatchId": block["MatchId"].values, "Season": block["Season"].values,
                "Date": block["Date"].values, "week": wk,
                "pH": p[:, 0], "pD": p[:, 1], "pA": p[:, 2],
                "y": block["FTR"].map({"H": 0, "D": 1, "A": 2}).values,
            }))
    out = {k: pd.concat(v, ignore_index=True) for k, v in preds.items()}
    out["_seconds"] = seconds
    return out


def tune_elo(matches: pd.DataFrame, ks=(3, 5, 7, 10, 15, 20, 30), hfas=(40, 70, 100)) -> pd.DataFrame:
    """Grid-search Elo K and home advantage by walk-forward RPS on the elo_tuning window."""
    from .metrics import rps

    mask = in_window(matches, "elo_tuning")
    rows = []
    for k in ks:
        for h in hfas:
            r = elo_ratings(matches, k=k, home_adv=h)
            res = walk_forward(matches, mask, [Elo(ratings=r, home_adv=h)])["elo"]
            p = res[["pH", "pD", "pA"]].to_numpy()
            rows.append({"k": k, "home_adv": h, "rps": float(rps(p, res["y"].values).mean())})
    return pd.DataFrame(rows).sort_values("rps").reset_index(drop=True)
