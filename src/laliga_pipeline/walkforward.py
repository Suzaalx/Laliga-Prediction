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


@dataclass
class DixonColes:
    xi: float = 0.0019
    regularization: float = 0.0
    min_matches_per_team: int = 10
    train_days: int = 5 * 365
    name: str = "dixon_coles"
    _prev: dict | None = field(default=None, repr=False)

    def predict(self, train, block):
        start = block["Date"].min()
        t = train[train["Date"] >= start - pd.Timedelta(days=self.train_days)]
        params = fit_dc_enhanced(t, xi=self.xi, regularization=self.regularization,
                                 min_matches_per_team=self.min_matches_per_team, init=self._prev)
        self._prev = params
        out = np.full((len(block), 3), np.nan)
        for i, (h, a) in enumerate(zip(block["HomeTeam"], block["AwayTeam"])):
            try:
                lh, la = expected_goals(params, h, a)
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
