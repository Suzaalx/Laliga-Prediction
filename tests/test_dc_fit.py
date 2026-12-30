"""The fit recovers known parameters from data simulated by the model itself."""
import numpy as np
import pandas as pd
import pytest

from laliga_pipeline.dc_model import fit_dc_enhanced, predict_match, score_matrix


def _simulate(n_teams=8, rounds=12, home_adv=0.3, rho=-0.1, seed=0, intercept=0.0):
    rng = np.random.default_rng(seed)
    teams = [f"t{i}" for i in range(n_teams)]
    atk = rng.normal(0, 0.35, n_teams); atk -= atk.mean()
    dfn = rng.normal(0, 0.35, n_teams); dfn -= dfn.mean()
    rows, day = [], pd.Timestamp("2020-08-01")
    for _ in range(rounds):
        for h in range(n_teams):
            for a in range(n_teams):
                if h == a:
                    continue
                lh = np.exp(intercept + atk[h] - dfn[a] + home_adv)
                la = np.exp(intercept + atk[a] - dfn[h])
                m = score_matrix(lh, la, rho, max_goals=10).ravel()
                k = rng.choice(m.size, p=m)
                hg, ag = divmod(k, 11)
                rows.append((day, teams[h], teams[a], hg, ag))
                day += pd.Timedelta(days=1)
    df = pd.DataFrame(rows, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    return df, dict(zip(teams, atk)), dict(zip(teams, dfn))


def test_fit_recovers_simulated_parameters():
    df, atk, dfn = _simulate()
    p = fit_dc_enhanced(df, xi=0.0, min_matches_per_team=1)
    assert p["converged"]
    assert p["home_adv"] == pytest.approx(0.3, abs=0.06)
    assert p["rho"] == pytest.approx(-0.1, abs=0.08)
    est_atk = np.array([p[f"attack_{t}"] for t in atk])
    assert np.corrcoef(est_atk, list(atk.values()))[0, 1] > 0.9
    est_dfn = np.array([p[f"defense_{t}"] for t in dfn])
    assert np.corrcoef(est_dfn, list(dfn.values()))[0, 1] > 0.9


def test_fit_is_deterministic():
    df, _, _ = _simulate(n_teams=4, rounds=4)
    a = fit_dc_enhanced(df, xi=0.001, min_matches_per_team=1)
    b = fit_dc_enhanced(df, xi=0.001, min_matches_per_team=1)
    assert a == b


def test_fitted_strong_team_is_favoured_both_ways():
    df, atk, dfn = _simulate()
    p = fit_dc_enhanced(df, xi=0.0, min_matches_per_team=1)
    strength = {t: atk[t] + dfn[t] for t in atk}
    best, worst = max(strength, key=strength.get), min(strength, key=strength.get)
    _, s = predict_match(p, best, worst)
    assert s["home_win"] > s["away_win"]
    _, s = predict_match(p, worst, best)
    assert s["away_win"] > s["home_win"]


def test_too_few_matches_raises_instead_of_fitting_nothing():
    df, _, _ = _simulate(n_teams=4, rounds=1)
    with pytest.raises(ValueError):
        fit_dc_enhanced(df, min_matches_per_team=100)


def test_analytic_gradient_matches_finite_differences():
    from scipy.optimize import approx_fprime
    from scipy.special import gammaln

    from laliga_pipeline.dc_model import _neg_log_lik, _nll_and_grad

    df, _, _ = _simulate(n_teams=6, rounds=3)
    teams = sorted(set(df.HomeTeam))
    idx = {t: i for i, t in enumerate(teams)}
    h, a = df.HomeTeam.map(idx).values, df.AwayTeam.map(idx).values
    gh, ga = df.FTHG.values, df.FTAG.values
    w = np.linspace(0.3, 1.0, len(df))
    n = len(teams)
    lf = (gammaln(gh + 1), gammaln(ga + 1))
    rng = np.random.default_rng(3)
    for _ in range(5):
        p = np.r_[rng.normal(0, 0.3, 2 * n), rng.normal(0.1, 0.1), 0.3, rng.uniform(-0.15, 0.1)]
        val, grad = _nll_and_grad(p, h, a, gh, ga, w, n, lf)
        assert val == pytest.approx(_neg_log_lik(p, h, a, gh, ga, w, n), rel=1e-10)
        num = approx_fprime(p, lambda q: _neg_log_lik(q, h, a, gh, ga, w, n), 1e-7)
        # Compare the gradient projected onto the identifiable (zero-mean) directions.
        proj = lambda g: np.r_[g[:n] - g[:n].mean(), g[n:2*n] - g[n:2*n].mean(), g[-3:]]  # noqa: E731
        assert np.allclose(proj(grad), proj(num), atol=1e-4)


def test_warm_start_reaches_same_optimum():
    df, _, _ = _simulate()
    cold = fit_dc_enhanced(df, xi=0.001, min_matches_per_team=1)
    warm = fit_dc_enhanced(df, xi=0.001, min_matches_per_team=1, init=cold)
    for k in ("home_adv", "rho", "attack_t0", "defense_t3"):
        assert warm[k] == pytest.approx(cold[k], abs=1e-4)


def test_home_advantage_is_not_confounded_with_league_scoring_level():
    """League-average away scoring of exp(0.25)=1.28 goals must not leak into home_adv."""
    df, _, _ = _simulate(n_teams=10, rounds=10, home_adv=0.2, intercept=0.25, seed=5)
    p = fit_dc_enhanced(df, xi=0.0, min_matches_per_team=1)
    assert p["home_adv"] == pytest.approx(0.2, abs=0.05)


def test_matches_penaltyblog_probabilities():
    pb = pytest.importorskip("penaltyblog")
    df, _, _ = _simulate(n_teams=8, rounds=6, home_adv=0.25, intercept=0.2, seed=7)
    ours = fit_dc_enhanced(df, xi=0.0, min_matches_per_team=1)
    m = pb.models.DixonColesGoalModel(df.FTHG.values, df.FTAG.values, df.HomeTeam.values,
                                      df.AwayTeam.values)
    m.fit()
    worst = 0.0
    for h in ours["teams"]:
        for a in ours["teams"]:
            if h != a:
                _, s = predict_match(ours, h, a, max_goals=15)
                g = m.predict(h, a, max_goals=15)
                worst = max(worst, abs(s["home_win"] - g.home_win), abs(s["draw"] - g.draw),
                            abs(s["away_win"] - g.away_win))
    # penaltyblog stops at a slightly lower likelihood on real data (see
    # docs/CROSSCHECK.md), so allow small probability differences...
    assert worst < 1e-2
    # ...but our optimum must be at least as good under the same likelihood.
    from laliga_pipeline.dc_model import _neg_log_lik

    P = m.get_params()
    teams = ours["teams"]
    idx = {t: i for i, t in enumerate(teams)}
    h, a = df.HomeTeam.map(idx).values, df.AwayTeam.map(idx).values
    at = np.array([P[f"attack_{t}"] for t in teams]); de = np.array([P[f"defence_{t}"] for t in teams])
    pbv = np.r_[at - at.mean(), -(de - de.mean()), at.mean() + de.mean(), P["home_advantage"], P["rho"]]
    ov = np.r_[[ours[f"attack_{t}"] for t in teams], [ours[f"defense_{t}"] for t in teams],
               ours["intercept"], ours["home_adv"], ours["rho"]]
    w = np.ones(len(df))
    args = (h, a, df.FTHG.values, df.FTAG.values, w, len(teams))
    assert _neg_log_lik(ov, *args) <= _neg_log_lik(pbv, *args) + 1e-6


def test_prior_team_without_matches_sits_at_prior_and_data_overrides_it():
    df, atk, dfn = _simulate(n_teams=6, rounds=6)
    p = fit_dc_enhanced(df, xi=0.0, min_matches_per_team=1, prior={"new": (-0.4, -0.3)},
                        prior_weight=50.0)
    assert p["attack_new"] == pytest.approx(-0.4, abs=0.02)
    assert p["defense_new"] == pytest.approx(-0.3, abs=0.02)
    # A team with plenty of data is barely moved by a weak prior.
    free = fit_dc_enhanced(df, xi=0.0, min_matches_per_team=1)
    pulled = fit_dc_enhanced(df, xi=0.0, min_matches_per_team=1, prior={"t0": (2.0, 2.0)},
                             prior_weight=0.5)
    assert abs(pulled["attack_t0"] - free["attack_t0"]) < 0.1
