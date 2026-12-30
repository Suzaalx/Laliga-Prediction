"""Baseline forecasters: historical frequencies, Elo, and bookmaker odds.

Each baseline uses only information available before kick-off. Closing odds
are a market benchmark: they are known at kick-off and so are legitimate to
compare against, but they are never used as a model input here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from .metrics import OUTCOME_INDEX

# ----------------------------------------------------------------- frequency


def frequency_probs(train: pd.DataFrame) -> np.ndarray:
    """Share of home wins, draws and away wins in the training matches."""
    y = train["FTR"].map(OUTCOME_INDEX).values
    return np.bincount(y, minlength=3) / len(y)


# ----------------------------------------------------------------------- Elo


def elo_ratings(matches: pd.DataFrame, k: float = 20.0, home_adv: float = 60.0,
                start: float = 1500.0) -> pd.DataFrame:
    """Pre-match Elo ratings for every match, computed strictly sequentially.

    A team entering the league (absent the previous season) starts at the mean
    rating of the teams that left after that season, or `start` in the first
    season. Returns columns elo_home, elo_away (before the match) aligned to
    matches.index. Matches must be sorted by date.
    """
    ratings: dict[str, float] = {}
    prev_teams: set[str] = set()
    elo_h = np.empty(len(matches))
    elo_a = np.empty(len(matches))
    seasons = matches["Season"].values
    homes = matches["HomeTeam"].values
    aways = matches["AwayTeam"].values
    results = matches["FTR"].map({"H": 1.0, "D": 0.5, "A": 0.0}).values
    current = None
    for i in range(len(matches)):
        if seasons[i] != current:
            current = seasons[i]
            season_teams = set(homes[seasons == current]) | set(aways[seasons == current])
            left = prev_teams - season_teams
            entry = np.mean([ratings[t] for t in left]) if left else start
            for t in season_teams - prev_teams:
                ratings[t] = entry
            prev_teams = season_teams
        h, a = homes[i], aways[i]
        rh, ra = ratings[h], ratings[a]
        elo_h[i], elo_a[i] = rh, ra
        exp_h = 1.0 / (1.0 + 10 ** (-(rh + home_adv - ra) / 400.0))
        delta = k * (results[i] - exp_h)
        ratings[h] = rh + delta
        ratings[a] = ra - delta
    return pd.DataFrame({"elo_home": elo_h, "elo_away": elo_a}, index=matches.index)


class OrderedLogit:
    """P(away) = s(c1 - b*x), P(away or draw) = s(c2 - b*x), with x the Elo difference."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> "OrderedLogit":
        x = np.asarray(x, float) / 100.0

        def nll(theta):
            b, c1, log_gap = theta
            c2 = c1 + np.exp(log_gap)
            p = self._probs(x, b, c1, c2)
            return -np.sum(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)))

        res = minimize(nll, np.array([0.5, -0.8, np.log(0.9)]), method="L-BFGS-B")
        self.b, self.c1 = res.x[0], res.x[1]
        self.c2 = self.c1 + np.exp(res.x[2])
        return self

    @staticmethod
    def _probs(x, b, c1, c2):
        p_away = expit(c1 - b * x)
        p_away_or_draw = expit(c2 - b * x)
        return np.column_stack([1 - p_away_or_draw, p_away_or_draw - p_away, p_away])

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._probs(np.asarray(x, float) / 100.0, self.b, self.c1, self.c2)


# -------------------------------------------------------------------- market

# Preferred order: Pinnacle closing, market-average closing, then pre-closing
# prices (Pinnacle, market average, BetBrain average, Bet365).
ODDS_SOURCES = ["PSC", "AvgC", "PS", "Avg", "BbAv", "B365"]


def market_probs(matches: pd.DataFrame, sources=ODDS_SOURCES) -> tuple[np.ndarray, np.ndarray]:
    """De-vigged (proportional) implied probabilities and the source used per row.

    Rows with no complete set of prices get NaN and source ''.
    """
    p = np.full((len(matches), 3), np.nan)
    used = np.array([""] * len(matches), dtype=object)
    for src in sources:
        cols = [src + s for s in ("H", "D", "A")]
        if not set(cols) <= set(matches.columns):
            continue
        odds = matches[cols].to_numpy(dtype=float)
        ok = np.isnan(p[:, 0]) & np.all(odds > 1.0, axis=1)
        inv = 1.0 / odds[ok]
        p[ok] = inv / inv.sum(axis=1, keepdims=True)
        used[ok] = src
    return p, used
