"""Scoring rules, baselines and the walk-forward runner."""
import numpy as np
import pandas as pd
import pytest

from laliga_pipeline.baselines import OrderedLogit, elo_ratings, frequency_probs, market_probs
from laliga_pipeline.metrics import block_bootstrap_diff, brier, log_loss, rps
from laliga_pipeline.walkforward import DixonColes, Elo, Frequency, walk_forward, week_id


# ------------------------------------------------------------------ metrics

def test_rps_known_values():
    p = np.array([[1.0, 0, 0], [1.0, 0, 0], [0.5, 0.3, 0.2], [1 / 3] * 3])
    y = np.array([0, 2, 1, 1])
    # perfect; maximally wrong; hand-computed: ((0.5-0)^2 + (0.8-1)^2)/2; uniform vs draw
    assert rps(p, y) == pytest.approx([0.0, 1.0, 0.145, (1 / 9 + 1 / 9) / 2])


def test_rps_rewards_ordinal_closeness():
    y = np.array([0])
    near = np.array([[0.0, 1.0, 0.0]])  # predicted draw, home won
    far = np.array([[0.0, 0.0, 1.0]])   # predicted away, home won
    assert rps(near, y) < rps(far, y)


def test_log_loss_and_brier():
    p = np.array([[0.5, 0.25, 0.25]])
    assert log_loss(p, np.array([1]))[0] == pytest.approx(np.log(4))
    assert brier(p, np.array([0]))[0] == pytest.approx(0.25 + 0.0625 * 2)


def test_bootstrap_ci_contains_mean_and_detects_clear_difference():
    rng = np.random.default_rng(0)
    a = rng.normal(0.20, 0.05, 2000)
    b = a + 0.01
    blocks = np.repeat(np.arange(200), 10)
    r = block_bootstrap_diff(a, b, blocks)
    assert r["ci_low"] <= r["mean"] <= r["ci_high"]
    assert r["mean"] == pytest.approx(-0.01)
    assert r["ci_high"] < 0 and r["p_a_better"] == 1.0


# ---------------------------------------------------------------- baselines

def _season(teams, season, start, seed):
    rng = np.random.default_rng(seed)
    rows, d = [], pd.Timestamp(start)
    for h in teams:
        for a in teams:
            if h != a:
                hg, ag = rng.poisson(1.5), rng.poisson(1.0)
                rows.append(dict(Date=d, Season=season, HomeTeam=h, AwayTeam=a, FTHG=hg, FTAG=ag,
                                 FTR="H" if hg > ag else "A" if hg < ag else "D",
                                 MatchId=f"{season}:{h}:{a}"))
                d += pd.Timedelta(days=2)
    return pd.DataFrame(rows)


def _league():
    t = ["a", "b", "c", "d", "e", "f"]
    return pd.concat([_season(t, "2018-19", "2018-08-01", 1),
                      _season(t[:5] + ["g"], "2019-20", "2019-08-01", 2),
                      _season(t[:5] + ["g"], "2020-21", "2020-08-01", 3)], ignore_index=True)


def test_elo_pre_match_ratings_do_not_use_the_match_result():
    m = _league()
    base = elo_ratings(m)
    k = 40
    m2 = m.copy()
    m2.loc[k, ["FTHG", "FTAG", "FTR"]] = [0, 9, "A"]
    pert = elo_ratings(m2)
    pd.testing.assert_frame_equal(base.loc[:k], pert.loc[:k])
    assert not base.loc[k + 1:].equals(pert.loc[k + 1:])


def test_elo_entering_team_takes_rating_of_team_it_replaces():
    m = _league()
    r = elo_ratings(m)
    first_g = m.index[(m.Season == "2019-20") & ((m.HomeTeam == "g") | (m.AwayTeam == "g"))][0]
    last_f = m.index[(m.Season == "2018-19") & ((m.HomeTeam == "f") | (m.AwayTeam == "f"))][-1]
    # f's rating after its last match = g's starting rating
    row = m.loc[last_f]
    pre = r.loc[last_f, "elo_home" if row.HomeTeam == "f" else "elo_away"]
    exp_h = 1 / (1 + 10 ** (-(r.loc[last_f, "elo_home"] + 60 - r.loc[last_f, "elo_away"]) / 400))
    res = {"H": 1, "D": 0.5, "A": 0}[row.FTR]
    delta = 20 * (res - exp_h)
    after = pre + delta if row.HomeTeam == "f" else pre - delta
    g_row = m.loc[first_g]
    assert r.loc[first_g, "elo_home" if g_row.HomeTeam == "g" else "elo_away"] == pytest.approx(after)


def test_ordered_logit_is_monotone_and_normalised():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 150, 3000)
    p_home = 1 / (1 + np.exp(-(x / 100 * 0.8 + 0.3)))
    y = np.where(rng.random(3000) < p_home, 0, np.where(rng.random(3000) < 0.5, 1, 2))
    model = OrderedLogit().fit(x, y)
    p = model.predict(np.array([-300, 0, 300]))
    assert np.allclose(p.sum(axis=1), 1)
    assert p[0, 0] < p[1, 0] < p[2, 0]
    assert p[0, 2] > p[1, 2] > p[2, 2]


def test_frequency_probs():
    df = pd.DataFrame({"FTR": ["H", "H", "D", "A"]})
    assert frequency_probs(df) == pytest.approx([0.5, 0.25, 0.25])


def test_market_probs_devig_and_fallback():
    df = pd.DataFrame({"PSCH": [2.0, np.nan], "PSCD": [4.0, np.nan], "PSCA": [4.0, np.nan],
                       "AvgCH": [9.0, 1.5], "AvgCD": [9.0, 4.0], "AvgCA": [9.0, 6.0]})
    p, used = market_probs(df)
    assert p[0] == pytest.approx([0.5, 0.25, 0.25])
    inv = np.array([1 / 1.5, 1 / 4, 1 / 6])
    assert p[1] == pytest.approx(inv / inv.sum())
    assert list(used) == ["PSC", "AvgC"]


# ------------------------------------------------------------- walk-forward

class Spy:
    name = "spy"

    def __init__(self):
        self.calls = []

    def predict(self, train, block):
        self.calls.append((train["Date"].max(), block["Date"].min(), block["Date"].max(),
                           len(set(train.index) & set(block.index))))
        return np.tile([0.4, 0.3, 0.3], (len(block), 1))


def test_walk_forward_trains_only_on_earlier_weeks():
    m = _league()
    spy = Spy()
    res = walk_forward(m, m.Season == "2020-21", [spy])
    assert len(res["spy"]) == (m.Season == "2020-21").sum()
    weeks = week_id(m["Date"])
    for train_max, block_min, block_max, overlap in spy.calls:
        assert overlap == 0
        assert train_max < block_min
        # a block never spans two calendar weeks
        assert week_id(pd.Series([block_min]))[0] == week_id(pd.Series([block_max]))[0]


def test_walk_forward_real_forecasters_produce_valid_probabilities():
    m = _league()
    res = walk_forward(m, m.Season == "2020-21",
                       [DixonColes(min_matches_per_team=5), Frequency(),
                        Elo(ratings=elo_ratings(m), home_adv=60)])
    for name in ("dixon_coles", "frequency", "elo"):
        p = res[name][["pH", "pD", "pA"]].dropna().to_numpy()
        assert len(p) > 0
        assert np.allclose(p.sum(axis=1), 1) and (p >= 0).all()


def test_pi_ratings_and_boosted_features_are_pre_match():
    from laliga_pipeline.boosted import build_features

    m = _league()
    base = build_features(m, 10, 60)
    k = 50
    m2 = m.copy()
    m2.loc[k, ["FTHG", "FTAG", "FTR"]] = [7, 0, "H"]
    pert = build_features(m2, 10, 60)
    pd.testing.assert_frame_equal(base.loc[:k], pert.loc[:k])
    assert not base.loc[k + 1:, ["pi_home", "pi_away"]].equals(pert.loc[k + 1:, ["pi_home", "pi_away"]])


def test_rest_features_count_only_earlier_matches():
    from laliga_pipeline.ratings import rest_features

    m = pd.DataFrame({"Date": pd.to_datetime(["2020-01-01", "2020-01-04", "2020-01-20", "2020-01-21"]),
                      "HomeTeam": ["a", "b", "a", "c"], "AwayTeam": ["b", "a", "c", "b"]})
    r = rest_features(m)
    assert list(r["rest_home"]) == [14, 3, 14, 1]    # a: first; b: 3 days; a: 16 days -> cap 14; c: played 01-20
    assert r.loc[3, "rest_away"] == 14               # b last played 01-04, 17 days earlier
    assert r.loc[1, "n14_away"] == 1                 # a played once in the previous 14 days
    assert r.loc[0, "n14_home"] == 0
