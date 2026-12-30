"""The Dixon-Coles low-score correction: exactly four cells, never negative."""
import itertools

import numpy as np
import pytest
from scipy.stats import poisson

from laliga_pipeline.dc_model import predict_match


def _model(lh, la, rho):
    return {
        "attack_h": np.log(lh), "defense_h": 0.0,
        "attack_a": np.log(la), "defense_a": 0.0,
        "home_adv": 0.0, "rho": rho,
    }


def test_only_four_low_score_cells_are_adjusted():
    lh, la, rho = 1.6, 1.1, -0.12
    m, _ = predict_match(_model(lh, la, rho), "h", "a", max_goals=10)
    g = np.arange(11)
    indep = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    ratio = m / indep
    mask = np.ones_like(ratio, dtype=bool)
    mask[:2, :2] = False
    # Outside the four cells the matrix is the independent Poisson matrix up to
    # one normalising constant.
    assert np.allclose(ratio[mask], ratio[mask][0], rtol=1e-10)
    c = ratio[mask][0]
    assert ratio[0, 0] / c == pytest.approx(1 - lh * la * rho)
    assert ratio[0, 1] / c == pytest.approx(1 + lh * rho)
    assert ratio[1, 0] / c == pytest.approx(1 + la * rho)
    assert ratio[1, 1] / c == pytest.approx(1 - rho)


@pytest.mark.parametrize(
    "lh,la,rho",
    list(itertools.product([0.2, 0.7, 1.5, 2.5, 4.0], [0.2, 0.7, 1.5, 2.5, 4.0], [-0.5, -0.2, 0.2, 0.5])),
)
def test_no_cell_is_negative(lh, la, rho):
    m, s = predict_match(_model(lh, la, rho), "h", "a")
    assert (m >= 0).all()
    assert m.sum() == pytest.approx(1.0)


def test_tau_is_nonnegative_inside_feasible_rho_range():
    from laliga_pipeline.dc_model import rho_bounds, tau

    lh = np.array([0.3, 1.0, 2.0, 3.5])
    la = np.array([3.0, 1.2, 0.5, 2.5])
    lo, hi = rho_bounds(lh, la)
    for rho in (lo, hi):
        for x, y in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            t = tau(np.full(4, x), np.full(4, y), lh, la, rho)
            assert (t >= -1e-12).all()
