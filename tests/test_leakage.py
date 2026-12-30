"""Pre-match features must not depend on the match they describe or any later one."""
import numpy as np
import pandas as pd
import pytest

from laliga_pipeline.features import create_feature_pipeline

TEAMS = ["a", "b", "c", "d"]


def _matches(n_rounds=8, seed=1):
    rng = np.random.default_rng(seed)
    rows, day = [], pd.Timestamp("2020-08-01")
    for _ in range(n_rounds):
        for h in TEAMS:
            for a in TEAMS:
                if h != a:
                    hg, ag = rng.poisson(1.5), rng.poisson(1.1)
                    rows.append({"Date": day, "Season": "2020-21", "HomeTeam": h, "AwayTeam": a,
                                 "FTHG": hg, "FTAG": ag,
                                 "FTR": "H" if hg > ag else "A" if hg < ag else "D",
                                 "HS": rng.integers(5, 20), "AS": rng.integers(5, 20),
                                 "HST": rng.integers(0, 8), "AST": rng.integers(0, 8)})
                    day += pd.Timedelta(days=1)
    return pd.DataFrame(rows)


def _feature_cols(f):
    return [c for c in f.columns if c.startswith(("H_", "A_", "diff_"))]


@pytest.mark.parametrize("k", [10, 40, 80])
def test_changing_a_score_does_not_change_that_or_earlier_features(k):
    df = _matches()
    base = create_feature_pipeline(df, windows=[3, 5])
    df2 = df.copy()
    df2.loc[k, ["FTHG", "FTAG", "HS", "AS", "HST", "AST"]] = [9, 0, 30, 1, 15, 0]
    df2.loc[k, "FTR"] = "H"
    pert = create_feature_pipeline(df2, windows=[3, 5])
    cols = _feature_cols(base)
    assert cols, "no feature columns produced"
    pd.testing.assert_frame_equal(base.loc[:k, cols], pert.loc[:k, cols])
    # ...but it does change some later match's features (the features are live).
    assert not base.loc[k + 1:, cols].equals(pert.loc[k + 1:, cols])


def test_last_5_at_a_teams_6th_match_uses_matches_1_to_5():
    df = _matches()
    f = create_feature_pipeline(df, windows=[5])
    team = "a"
    rows = df[(df.HomeTeam == team) | (df.AwayTeam == team)].index[:6]
    gf = [df.loc[i, "FTHG"] if df.loc[i, "HomeTeam"] == team else df.loc[i, "FTAG"] for i in rows]
    sixth = rows[5]
    side = "H_" if df.loc[sixth, "HomeTeam"] == team else "A_"
    assert f.loc[sixth, f"{side}gf_mean_r5"] == pytest.approx(np.mean(gf[:5]))


def test_first_match_has_no_history():
    df = _matches()
    f = create_feature_pipeline(df, windows=[3])
    assert f.loc[0, "H_gf_mean_r3"] != f.loc[0, "H_gf_mean_r3"]  # NaN
