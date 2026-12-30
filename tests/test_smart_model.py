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


def test_quick_evaluation_scores_every_match(tmp_path):
    rows = []
    for i in range(160):
        home, away = ("strong", "weak") if i % 2 == 0 else ("weak", "strong")
        hg, ag = (2, 0) if home == "strong" else (0, 2)
        rows.append({"HomeTeam": home, "AwayTeam": away, "FTHG": hg, "FTAG": ag,
                     "FTR": "H" if hg > ag else "A"})
    df = pd.DataFrame(rows)
    m = SmartDixonColesModel(cache_dir=str(tmp_path))
    perf = m._quick_evaluation(df, PARAMS, test_size=100)
    assert perf["test_matches"] == 100
    assert perf["accuracy"] == pytest.approx(1.0)
    assert 0 < perf["log_loss"] < np.log(3)
