"""The backend's probability code must agree with the shared model package."""
import os
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    pytest.importorskip("fastapi")
    pytest.importorskip("sqlalchemy")
    os.environ.setdefault("DATABASE_URL", f"sqlite:///{tmp_path_factory.mktemp('db') / 't.db'}")
    sys.path.insert(0, str(BACKEND))
    from app.services.prediction_service import PredictionService

    return PredictionService()


def test_backend_strong_home_side_is_favoured(service):
    strong = {"attack_strength": 2.0, "defense_strength": 2.0}
    weak = {"attack_strength": 0.6, "defense_strength": 0.6}
    home = service.calculate_dixon_coles_probabilities(strong, weak)
    assert home["expected_home_goals"] > home["expected_away_goals"]
    assert home["home_win_prob"] > home["away_win_prob"]
    away = service.calculate_dixon_coles_probabilities(weak, strong)
    assert away["away_win_prob"] > away["home_win_prob"]
    for p in (home, away):
        assert p["home_win_prob"] + p["draw_prob"] + p["away_win_prob"] == pytest.approx(1.0)
