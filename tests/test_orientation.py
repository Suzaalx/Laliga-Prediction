"""Home/away orientation and probability-sum tests.

The score matrix is indexed matrix[home_goals, away_goals], so a home win is
home_goals > away_goals: the strictly *lower* triangle.
"""
import numpy as np
import pytest

from laliga_pipeline.dc_model import predict_match


def _model(lam_strong=3.27, lam_weak=0.73, home_adv=0.0, rho=-0.1):
    # Defense set to zero so that expected goals are exp(attack +/- home_adv).
    return {
        "attack_strong": np.log(lam_strong),
        "defense_strong": 0.0,
        "attack_weak": np.log(lam_weak),
        "defense_weak": 0.0,
        "home_adv": home_adv,
        "rho": rho,
    }


def test_stronger_side_favoured_at_home():
    _, s = predict_match(_model(), "strong", "weak")
    assert s["expected_home_goals"] > s["expected_away_goals"]
    assert s["home_win"] > s["away_win"]
    assert s["home_win"] > 0.7


def test_stronger_side_favoured_away():
    _, s = predict_match(_model(), "weak", "strong")
    assert s["away_win"] > s["home_win"]
    assert s["away_win"] > 0.7


def test_swapping_venue_mirrors_probabilities_without_home_advantage():
    _, ab = predict_match(_model(home_adv=0.0), "strong", "weak")
    _, ba = predict_match(_model(home_adv=0.0), "weak", "strong")
    assert ab["home_win"] == pytest.approx(ba["away_win"], abs=1e-12)
    assert ab["away_win"] == pytest.approx(ba["home_win"], abs=1e-12)
    assert ab["draw"] == pytest.approx(ba["draw"], abs=1e-12)


def test_most_likely_score_is_home_away_ordered():
    _, s = predict_match(_model(), "strong", "weak")
    h, a = s["most_likely_score"]
    assert h > a


@pytest.mark.parametrize("home,away", [("strong", "weak"), ("weak", "strong"), ("strong", "strong")])
def test_probabilities_sum_to_one(home, away):
    m, s = predict_match(_model(home_adv=0.25), home, away)
    assert m.sum() == pytest.approx(1.0, abs=1e-12)
    assert s["home_win"] + s["draw"] + s["away_win"] == pytest.approx(1.0, abs=1e-12)


def test_unknown_team_raises():
    with pytest.raises(ValueError):
        predict_match(_model(), "strong", "nobody")


def test_backtest_probs_orientation_matches_predict_match():
    from laliga_pipeline.backtest import _probs

    p = _probs(_model(home_adv=0.25), "strong", "weak")
    _, s = predict_match(_model(home_adv=0.25), "strong", "weak")
    assert p == pytest.approx([s["home_win"], s["draw"], s["away_win"]], abs=1e-12)
