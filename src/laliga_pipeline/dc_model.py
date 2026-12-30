"""Dixon-Coles model (Dixon & Coles, 1997).

Goals are independent Poisson with
    lambda_home = exp(intercept + attack[home] - defense[away] + home_adv)
    lambda_away = exp(intercept + attack[away] - defense[home])
Attack and defence are centred at zero (an average team); the intercept carries
the league's scoring level and is not regularised.
multiplied by the standard low-score correction tau on the four cells
0-0, 0-1, 1-0 and 1-1. Matches are weighted by exp(-xi * days_before_last_match).

Score matrices are indexed matrix[home_goals, away_goals]. A home win is
home_goals > away_goals, i.e. the strictly lower triangle.

This module is the single implementation of the model. The backend,
walk-forward evaluation (walkforward.py) and CLI all import it.
"""
from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson

_EPS = 1e-12


def rho_bounds(lh, la):
    """Interval of rho for which every tau cell is non-negative.

    tau(0,0) = 1 - lh*la*rho >= 0  ->  rho <= 1/(lh*la)
    tau(0,1) = 1 + lh*rho    >= 0  ->  rho >= -1/lh
    tau(1,0) = 1 + la*rho    >= 0  ->  rho >= -1/la
    tau(1,1) = 1 - rho       >= 0  ->  rho <= 1
    """
    lh = np.asarray(lh, dtype=float)
    la = np.asarray(la, dtype=float)
    lo = np.maximum(-1.0 / lh, -1.0 / la)
    hi = np.minimum(1.0 / (lh * la), 1.0)
    return lo, hi


def tau(x, y, lh, la, rho):
    """Standard Dixon-Coles correction for scores (x, y). Vectorised.

    rho is clipped to the feasible interval for each (lh, la), so the result is
    never negative.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    lh = np.asarray(lh, dtype=float)
    la = np.asarray(la, dtype=float)
    lo, hi = rho_bounds(lh, la)
    r = np.clip(rho, lo, hi)
    out = np.ones(np.broadcast(x, y, lh, la, r).shape)
    out = np.where((x == 0) & (y == 0), 1.0 - lh * la * r, out)
    out = np.where((x == 0) & (y == 1), 1.0 + lh * r, out)
    out = np.where((x == 1) & (y == 0), 1.0 + la * r, out)
    out = np.where((x == 1) & (y == 1), 1.0 - r, out)
    return out


def score_matrix(lh: float, la: float, rho: float, max_goals: int = 10) -> np.ndarray:
    """Normalised probability matrix[home_goals, away_goals]."""
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    lo, hi = rho_bounds(lh, la)
    r = float(np.clip(rho, lo, hi))
    m[0, 0] *= 1.0 - lh * la * r
    m[0, 1] *= 1.0 + lh * r
    m[1, 0] *= 1.0 + la * r
    m[1, 1] *= 1.0 - r
    return m / m.sum()


def outcome_probs(matrix: np.ndarray) -> np.ndarray:
    """[P(home win), P(draw), P(away win)] from matrix[home_goals, away_goals]."""
    home = np.tril(matrix, k=-1).sum()
    draw = np.trace(matrix)
    away = np.triu(matrix, k=1).sum()
    return np.array([home, draw, away]) / (home + draw + away)


def _weights(xi: float, dates: pd.Series, decay_type: str = "exponential") -> np.ndarray:
    days = (dates.max() - dates).dt.days.values.astype(float)
    if decay_type == "exponential":
        return np.exp(-xi * days)
    if decay_type == "linear":
        span = days.max() if days.max() > 0 else 1.0
        return np.maximum(0.0, 1.0 - xi * days / span)
    if decay_type == "gaussian":
        return np.exp(-0.5 * (xi * days) ** 2)
    raise ValueError(f"Unknown decay_type: {decay_type}")


def _neg_log_lik(params, home_i, away_i, gh, ga, w, n):
    atk = params[:n] - params[:n].mean()
    dfn = params[n:2 * n] - params[n:2 * n].mean()
    mu, home_adv, rho = params[-3], params[-2], params[-1]
    lh = np.exp(mu + atk[home_i] - dfn[away_i] + home_adv)
    la = np.exp(mu + atk[away_i] - dfn[home_i])
    ll = (
        poisson.logpmf(gh, lh)
        + poisson.logpmf(ga, la)
        + np.log(np.maximum(tau(gh, ga, lh, la, rho), _EPS))
    )
    return -np.sum(w * ll)


def _nll_and_grad(params, home_i, away_i, gh, ga, w, n, log_fact):
    """Weighted negative log-likelihood and its analytic gradient.

    Where rho is clipped to the feasible interval for a match, the gradient
    with respect to rho is taken as zero for that match (a subgradient).
    """
    atk = params[:n] - params[:n].mean()
    dfn = params[n:2 * n] - params[n:2 * n].mean()
    mu, home_adv, rho = params[-3], params[-2], params[-1]
    lh = np.exp(mu + atk[home_i] - dfn[away_i] + home_adv)
    la = np.exp(mu + atk[away_i] - dfn[home_i])

    lo, hi = rho_bounds(lh, la)
    r = np.clip(rho, lo, hi)
    free = (r == rho).astype(float)
    c00 = (gh == 0) & (ga == 0)
    c01 = (gh == 0) & (ga == 1)
    c10 = (gh == 1) & (ga == 0)
    c11 = (gh == 1) & (ga == 1)
    t = np.ones_like(lh)
    t = np.where(c00, 1 - lh * la * r, t)
    t = np.where(c01, 1 + lh * r, t)
    t = np.where(c10, 1 + la * r, t)
    t = np.where(c11, 1 - r, t)
    # d tau / d log(lambda_h), d log(lambda_a), d r
    dt_h = np.where(c00, -lh * la * r, 0.0) + np.where(c01, lh * r, 0.0)
    dt_a = np.where(c00, -lh * la * r, 0.0) + np.where(c10, la * r, 0.0)
    dt_r = (np.where(c00, -lh * la, 0.0) + np.where(c01, lh, 0.0)
            + np.where(c10, la, 0.0) + np.where(c11, -1.0, 0.0))
    floored = t <= _EPS
    t_safe = np.where(floored, _EPS, t)
    inv_t = np.where(floored, 0.0, 1.0 / t_safe)

    ll = (gh * np.log(lh) - lh - log_fact[0]) + (ga * np.log(la) - la - log_fact[1]) + np.log(t_safe)
    g_h = w * ((gh - lh) + dt_h * inv_t)   # d ll / d log(lambda_h)
    g_a = w * ((ga - la) + dt_a * inv_t)   # d ll / d log(lambda_a)
    g_r = w * dt_r * inv_t * free

    g_atk = np.bincount(home_i, g_h, n) + np.bincount(away_i, g_a, n)
    g_dfn = -np.bincount(away_i, g_h, n) - np.bincount(home_i, g_a, n)
    grad = np.r_[g_atk - g_atk.mean(), g_dfn - g_dfn.mean(), g_h.sum() + g_a.sum(), g_h.sum(), g_r.sum()]
    return -np.sum(w * ll), -grad


def fit_dc_enhanced(
    df: pd.DataFrame,
    xi: float = 0.01,
    decay_type: str = "exponential",
    regularization: float = 0.0,
    min_matches_per_team: int = 10,
    init: Optional[Dict] = None,
    prior: Optional[Dict[str, Tuple[float, float]]] = None,
    prior_weight: float = 0.0,
) -> Dict:
    """Fit Dixon-Coles by weighted maximum likelihood.

    df needs Date, HomeTeam, AwayTeam, FTHG, FTAG. Teams with fewer than
    min_matches_per_team matches are excluded from the fit (and so cannot be
    predicted); the returned dict lists the teams that were fitted.
    init: a previous fit to warm-start from (teams it lacks start at 0).
    prior: {team: (attack, defence)} centres for a quadratic penalty with
        strength prior_weight (e.g. newly promoted teams). These teams are fitted
        whatever their match count; with no matches they sit at the prior.
    """
    prior = prior or {}
    counts = pd.concat([df["HomeTeam"], df["AwayTeam"]]).value_counts()
    keep = set(counts[counts >= min_matches_per_team].index) | set(prior)
    d = df[df["HomeTeam"].isin(keep) & df["AwayTeam"].isin(keep)]
    if d.empty:
        raise ValueError(
            f"no matches left after requiring {min_matches_per_team} matches per team"
        )

    teams = np.sort(np.unique(np.r_[d["HomeTeam"].values, d["AwayTeam"].values, list(prior)]))
    idx = {t: i for i, t in enumerate(teams)}
    home_i = d["HomeTeam"].map(idx).values
    away_i = d["AwayTeam"].map(idx).values
    gh = d["FTHG"].values.astype(int)
    ga = d["FTAG"].values.astype(int)
    w = _weights(xi, d["Date"], decay_type)
    n = len(teams)

    mu0 = float(np.log(max((gh.mean() + ga.mean()) / 2, 0.1)))
    x0 = np.r_[np.zeros(2 * n), mu0, 0.25, -0.05]
    if init is not None:
        for i, t in enumerate(teams):
            x0[i] = init.get(f"attack_{t}", 0.0)
            x0[n + i] = init.get(f"defense_{t}", 0.0)
        x0[-3] = init.get("intercept", mu0)
        x0[-2], x0[-1] = init.get("home_adv", 0.25), init.get("rho", -0.05)
    log_fact = (gammaln(gh + 1), gammaln(ga + 1))
    p_idx = np.array([idx[t] for t in prior], dtype=int)
    p_atk = np.array([prior[t][0] for t in prior], dtype=float)
    p_dfn = np.array([prior[t][1] for t in prior], dtype=float)

    def objective(p):
        val, grad = _nll_and_grad(p, home_i, away_i, gh, ga, w, n, log_fact)
        if regularization > 0:
            val += regularization * np.sum(p[:2 * n] ** 2)
            grad = grad.copy()
            grad[:2 * n] += 2 * regularization * p[:2 * n]
        if prior_weight > 0 and len(p_idx):
            # Penalise the centred parameters, which are what get reported.
            atk = p[:n] - p[:n].mean()
            dfn = p[n:2 * n] - p[n:2 * n].mean()
            ra, rd = atk[p_idx] - p_atk, dfn[p_idx] - p_dfn
            val += prior_weight * (np.sum(ra ** 2) + np.sum(rd ** 2))
            ga_ = np.zeros(n); gd_ = np.zeros(n)
            np.add.at(ga_, p_idx, 2 * prior_weight * ra)
            np.add.at(gd_, p_idx, 2 * prior_weight * rd)
            grad = grad.copy()
            grad[:n] += ga_ - ga_.mean()
            grad[n:2 * n] += gd_ - gd_.mean()
        return val, grad

    bounds = [(None, None)] * (2 * n) + [(-3.0, 3.0), (-1.0, 1.0), (-1.0, 1.0)]
    res = minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-8})
    if not res.success:
        warnings.warn(f"Optimization did not converge: {res.message}")

    x = res.x.copy()
    x[:n] -= x[:n].mean()
    x[n:2 * n] -= x[n:2 * n].mean()

    out = {f"attack_{t}": float(x[i]) for i, t in enumerate(teams)}
    out.update({f"defense_{t}": float(x[n + i]) for i, t in enumerate(teams)})
    out["intercept"] = float(x[-3])
    out["home_adv"] = float(x[-2])
    out["rho"] = float(x[-1])
    out["teams"] = teams.tolist()
    out["xi"] = xi
    out["decay_type"] = decay_type
    out["log_likelihood"] = float(-res.fun)
    out["converged"] = bool(res.success)
    out["n_matches"] = int(len(d))
    return out


def expected_goals(model: Dict, home_team: str, away_team: str) -> Tuple[float, float]:
    try:
        mu = model.get("intercept", 0.0)
        lh = np.exp(mu + model[f"attack_{home_team}"] - model[f"defense_{away_team}"] + model["home_adv"])
        la = np.exp(mu + model[f"attack_{away_team}"] - model[f"defense_{home_team}"])
    except KeyError as e:
        raise ValueError(f"Team not found in model: {e}") from None
    return float(lh), float(la)


def predict_match(model: Dict, home_team: str, away_team: str,
                  max_goals: int = 10) -> Tuple[np.ndarray, Dict]:
    """Return (matrix[home_goals, away_goals], summary)."""
    lh, la = expected_goals(model, home_team, away_team)
    m = score_matrix(lh, la, model["rho"], max_goals)
    home_win, draw, away_win = outcome_probs(m)
    summary = {
        "home_win": float(home_win),
        "draw": float(draw),
        "away_win": float(away_win),
        "expected_home_goals": lh,
        "expected_away_goals": la,
        "most_likely_score": tuple(int(v) for v in np.unravel_index(m.argmax(), m.shape)),
    }
    return m, summary


def fit_dc(df: pd.DataFrame, xi: float = 0.001, min_matches_per_team: int = 10):
    return fit_dc_enhanced(df, xi, decay_type="exponential", regularization=0.0,
                           min_matches_per_team=min_matches_per_team)
