"""Scoring rules for [P(home), P(draw), P(away)] forecasts.

Outcome codes: 0 = home win, 1 = draw, 2 = away win (an ordered scale, which
the ranked probability score uses).
"""
from __future__ import annotations

import numpy as np

OUTCOME_INDEX = {"H": 0, "D": 1, "A": 2}


def onehot(y: np.ndarray) -> np.ndarray:
    out = np.zeros((len(y), 3))
    out[np.arange(len(y)), y] = 1.0
    return out


def rps(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-match ranked probability score (lower is better), range [0, 1]."""
    cp = np.cumsum(p, axis=1)[:, :2]
    co = np.cumsum(onehot(y), axis=1)[:, :2]
    return 0.5 * np.sum((cp - co) ** 2, axis=1)


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Per-match negative log probability of the outcome (natural log)."""
    return -np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0))


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-match multi-class Brier score, range [0, 2]."""
    return np.sum((p - onehot(y)) ** 2, axis=1)


SCORES = {"rps": rps, "log_loss": log_loss, "brier": brier}


def summarise(p: np.ndarray, y: np.ndarray) -> dict:
    return {"n": int(len(y)), **{k: float(f(p, y).mean()) for k, f in SCORES.items()}}


def calibration(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Reliability table per outcome: mean forecast vs observed frequency per bin."""
    rows = []
    o = onehot(y)
    edges = np.linspace(0, 1, n_bins + 1)
    for k, name in enumerate(["home", "draw", "away"]):
        b = np.clip(np.digitize(p[:, k], edges[1:-1]), 0, n_bins - 1)
        for i in range(n_bins):
            m = b == i
            if m.any():
                rows.append({"outcome": name, "bin": i, "n": int(m.sum()),
                             "mean_forecast": float(p[m, k].mean()),
                             "observed": float(o[m, k].mean())})
    return rows


def expected_calibration_error(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Count-weighted mean |forecast - observed| over bins and outcomes."""
    rows = calibration(p, y, n_bins)
    n = sum(r["n"] for r in rows)
    return float(sum(r["n"] * abs(r["mean_forecast"] - r["observed"]) for r in rows) / n)


def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, blocks: np.ndarray,
                         n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) with a percentile CI, resampling whole blocks (e.g. weeks).

    a and b are per-match scores of two forecasts on the same matches. Matches
    in one week share information (same fitted model), so weeks are resampled.
    """
    d = np.asarray(a) - np.asarray(b)
    uniq, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, d, len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_a_better": float((boot < 0).mean())}
