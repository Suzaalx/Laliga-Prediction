"""Pre-match team features.

Every feature for a match is computed only from that team's *earlier* matches:
per-team series are shifted by one match before any rolling window, streak or
head-to-head aggregate is taken. A match's own result never enters its features
(tests/test_leakage.py checks this by perturbing scores).

Output columns are prefixed H_ (home team), A_ (away team) and diff_ (H - A).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

_STATS = {  # long-format name: (home column, away column)
    "shots": ("HS", "AS"),
    "sot": ("HST", "AST"),
    "fouls": ("HF", "AF"),
    "corners": ("HC", "AC"),
    "yellows": ("HY", "AY"),
    "reds": ("HR", "AR"),
}


def to_long(df: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match, with a 'match' column pointing at df's index."""
    need = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    sides = []
    for side, team, opp, gf, ga in (("home", "HomeTeam", "AwayTeam", "FTHG", "FTAG"),
                                    ("away", "AwayTeam", "HomeTeam", "FTAG", "FTHG")):
        s = pd.DataFrame({
            "match": df.index, "Date": df["Date"].values,
            "team": df[team].values, "opp": df[opp].values,
            "venue": side, "gf": df[gf].values, "ga": df[ga].values,
        })
        for name, (hc, ac) in _STATS.items():
            col = hc if side == "home" else ac
            s[name] = df[col].values if col in df.columns else np.nan
        sides.append(s)
    long = pd.concat(sides, ignore_index=True)
    long["gd"] = long["gf"] - long["ga"]
    long["points"] = np.select([long["gd"] > 0, long["gd"] == 0], [3, 1], 0)
    long["win"] = (long["gd"] > 0).astype(float)
    long["loss"] = (long["gd"] < 0).astype(float)
    return long.sort_values(["Date", "match", "venue"], kind="stable").reset_index(drop=True)


def _streak(x: pd.Series) -> pd.Series:
    """Length of the current run of 1s ending at each position."""
    return x.groupby((x != 1).cumsum()).cumsum()


def rolling_form(long: pd.DataFrame, windows: Sequence[int],
                 stats: Sequence[str] = ("gf", "ga", "gd", "points", "shots", "sot")) -> pd.DataFrame:
    """Rolling means of each team's previous `w` matches (excluding the current one)."""
    long = long.sort_values(["team", "Date", "match"], kind="stable")
    stats = [s for s in stats if long[s].notna().any()]
    g = long.groupby("team", sort=False)
    prev = g[stats + ["win", "loss"]].shift(1)  # strictly earlier matches
    prev["team"] = long["team"].values
    pg = prev.groupby("team", sort=False)
    out = long[["match", "team", "venue"]].copy()
    for w in windows:
        for s in stats:
            out[f"{s}_mean_r{w}"] = pg[s].transform(lambda x: x.rolling(w, min_periods=1).mean())
    out["matches_played"] = g.cumcount()
    out["win_streak"] = pg["win"].transform(lambda x: _streak(x.fillna(0)))
    out["loss_streak"] = pg["loss"].transform(lambda x: _streak(x.fillna(0)))
    return out


def head_to_head(long: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Mean goal difference in the previous `n` meetings with this opponent."""
    long = long.sort_values(["Date", "match"], kind="stable")
    keys = [long["team"], long["opp"]]
    prev = long.groupby(keys, sort=False)["gd"].shift(1)
    out = long[["match", "team", "venue"]].copy()
    out[f"h2h_gd_mean_{n}"] = prev.groupby(keys, sort=False).transform(
        lambda x: x.rolling(n, min_periods=1).mean())
    out["h2h_meetings"] = long.groupby(keys, sort=False).cumcount()
    return out


def assemble(df: pd.DataFrame, team_feats: pd.DataFrame) -> pd.DataFrame:
    """Attach H_/A_/diff_ features to the match table (same index as df)."""
    cols = [c for c in team_feats.columns if c not in ("match", "team", "venue")]
    h = team_feats[team_feats["venue"] == "home"].set_index("match")[cols].add_prefix("H_")
    a = team_feats[team_feats["venue"] == "away"].set_index("match")[cols].add_prefix("A_")
    m = df.join(h).join(a)
    diffs = pd.DataFrame({f"diff_{c}": m[f"H_{c}"] - m[f"A_{c}"] for c in cols}, index=m.index)
    return pd.concat([m, diffs], axis=1)


def create_feature_pipeline(df: pd.DataFrame, windows: Sequence[int] = (5, 10),
                            include_h2h: bool = True) -> pd.DataFrame:
    """Pre-match features for every match in df (index preserved)."""
    long = to_long(df)
    feats = rolling_form(long, windows)
    if include_h2h:
        feats = feats.merge(head_to_head(long), on=["match", "team", "venue"], how="left")
    return assemble(df, feats)
