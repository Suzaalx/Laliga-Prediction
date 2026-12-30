"""SmartDixonColesModel must use predict_match's real return type."""
import numpy as np
import pandas as pd
import pytest

from laliga_pipeline.smart_model import SmartDixonColesModel


PARAMS = {
    "attack_strong": np.log(2.5), "defense_strong": 0.3,
    "attack_weak": np.log(0.8), "defense_weak": -0.3,
    "home_adv": 0.25, "rho": -0.08,
}


def test_predict_returns_oriented_normalised_probabilities(tmp_path):
    m = SmartDixonColesModel(cache_dir=str(tmp_path))
    m.current_params = PARAMS
    out = m.predict("strong", "weak")
    p = out["probabilities"]
    assert sum(p.values()) == pytest.approx(1.0)
    assert p["home_win"] > p["away_win"]
    assert out["predicted_outcome"] == "Home Win"
    rev = m.predict("weak", "strong")["probabilities"]
    assert rev["away_win"] > rev["home_win"]
