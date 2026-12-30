"""Gradient-boosted H/D/A classifier on pre-match ratings, and forecast blends."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .baselines import elo_ratings
from .ratings import pi_ratings, rest_features

FEATURE_SETS = {
    "ratings": ["elo_home", "elo_away", "elo_diff", "pi_home", "pi_away", "pi_gd"],
    "ratings+rest": ["elo_home", "elo_away", "elo_diff", "pi_home", "pi_away", "pi_gd",
                     "rest_home", "rest_away", "rest_diff", "n14_home", "n14_away"],
}


def build_features(matches: pd.DataFrame, elo_k: float, elo_hfa: float) -> pd.DataFrame:
    """Pre-match feature table aligned to matches.index (all sequential, leak-free)."""
    elo = elo_ratings(matches, k=elo_k, home_adv=elo_hfa)
    f = pd.concat([elo, pi_ratings(matches), rest_features(matches)], axis=1)
    f["elo_diff"] = f["elo_home"] + elo_hfa - f["elo_away"]
    return f


@dataclass
class Boosted:
    """XGBoost multi-class model refitted weekly on the last train_days of matches."""
    features: pd.DataFrame
    feature_set: str = "ratings"
    train_days: int = 5 * 365
    n_estimators: int = 300
    max_depth: int = 3
    learning_rate: float = 0.03
    name: str = "boosted"
    _cols: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        self._cols = FEATURE_SETS[self.feature_set]

    def predict(self, train, block):
        from xgboost import XGBClassifier

        start = block["Date"].min()
        t = train[train["Date"] >= start - pd.Timedelta(days=self.train_days)]
        y = t["FTR"].map({"H": 0, "D": 1, "A": 2}).values
        model = XGBClassifier(objective="multi:softprob", n_estimators=self.n_estimators,
                              max_depth=self.max_depth, learning_rate=self.learning_rate,
                              subsample=0.8, min_child_weight=10, reg_lambda=1.0,
                              tree_method="hist", random_state=0, n_jobs=1)
        model.fit(self.features.loc[t.index, self._cols].to_numpy(), y)
        return model.predict_proba(self.features.loc[block.index, self._cols].to_numpy())


def blend(a: pd.DataFrame, b: pd.DataFrame, w: float) -> pd.DataFrame:
    """w * a + (1 - w) * b on aligned prediction frames."""
    out = a.copy()
    cols = ["pH", "pD", "pA"]
    out[cols] = w * a[cols].to_numpy() + (1 - w) * b[cols].to_numpy()
    return out
