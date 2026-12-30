"""The production model configuration.

This must equal what the validation ablation selects (experiments.run_ablation);
evaluate.py refuses to write docs/RESULTS.md if they disagree. Change it only by
re-running the ablation, never by hand-tuning on the test window.
"""

FINAL_MODEL = {
    "model": "blend",
    "w": 0.9,
    "a": {"model": "dixon_coles", "xi": 0.002, "regularization": 1.0,
          "new_teams": "prior", "prior_weight": 10.0},
    "b": {"model": "boosted", "feature_set": "ratings+rest"},
}

# Elo constants for the baseline and the boosted model's features, tuned on
# 2005-06 to 2011-12 (see the Elo tuning table in docs/RESULTS.md).
ELO_K = 10.0
ELO_HOME_ADV = 100.0

MODEL_VERSION = "dc-blend-2026.12"
