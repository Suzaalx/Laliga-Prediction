"""Model development on the validation window, one change at a time.

Each step proposes a candidate; it is kept only if its validation RPS beats the
current best on the same matches. The ladder, the grids and the decision for
each step are written into docs/RESULTS.md by evaluate.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .boosted import Boosted, blend, build_features
from .metrics import block_bootstrap_diff, rps
from .walkforward import DixonColes, in_window, season_teams, walk_forward

XI_GRID = (0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004)
REG_GRID = (0.0, 0.3, 1.0, 3.0)
PRIOR_GRID = (1.0, 3.0, 10.0, 30.0)
BLEND_GRID = tuple(np.round(np.arange(0.0, 1.01, 0.1), 1))


@dataclass
class Step:
    name: str
    description: str
    rps: float
    baseline_rps: float
    n: int
    delta: dict
    kept: bool
    note: str = ""


@dataclass
class Ablation:
    steps: list = field(default_factory=list)
    grids: dict = field(default_factory=dict)
    selected: dict = field(default_factory=dict)
    preds: dict = field(default_factory=dict)


def _rps(df) -> np.ndarray:
    return rps(df[["pH", "pD", "pA"]].to_numpy(), df["y"].values)


def _covered(df) -> pd.Series:
    return df[["pH", "pD", "pA"]].notna().all(axis=1)


def _compare(cand: pd.DataFrame, best: pd.DataFrame, mask: pd.Series) -> tuple[float, float, dict]:
    c, b = cand[mask], best[mask]
    d = block_bootstrap_diff(_rps(c), _rps(b), c["week"].values)
    return float(_rps(c).mean()), float(_rps(b).mean()), d


def make_forecaster(cfg: dict, matches: pd.DataFrame, features: pd.DataFrame | None = None):
    kind = cfg["model"]
    if kind == "dixon_coles":
        return DixonColes(xi=cfg["xi"], regularization=cfg["regularization"],
                          new_teams=cfg.get("new_teams", "skip"),
                          prior_weight=cfg.get("prior_weight", 0.0),
                          teams_by_season=season_teams(matches), name=cfg.get("name", "dixon_coles"))
    if kind == "boosted":
        return Boosted(features=features, feature_set=cfg["feature_set"], name=cfg.get("name", "boosted"))
    if kind == "blend":
        return Blend(make_forecaster(cfg["a"], matches, features),
                     make_forecaster(cfg["b"], matches, features), cfg["w"], cfg.get("name", "blend"))
    raise ValueError(kind)


@dataclass
class Blend:
    a: object
    b: object
    w: float
    name: str = "blend"

    def predict(self, train, block):
        return self.w * self.a.predict(train, block) + (1 - self.w) * self.b.predict(train, block)


def run_ablation(matches: pd.DataFrame, elo_k: float, elo_hfa: float, log=print) -> Ablation:
    ab = Ablation()
    mask = in_window(matches, "validation")
    tbs = season_teams(matches)

    def dc(name, **kw):
        return DixonColes(name=name, teams_by_season=tbs, **kw)

    # Step 0 -- untuned reference (Phase 3 configuration).
    res = walk_forward(matches, mask, [dc("dc_untuned")])
    base = res["dc_untuned"]
    cover = _covered(base)
    ab.preds["dc_untuned"] = base
    log(f"step0 untuned rps={_rps(base[cover]).mean():.5f} n={int(cover.sum())}")

    # Step 1 -- tune xi and regularisation (matches Dixon-Coles can cover).
    forecasters = [dc(f"dc_xi{xi}_reg{r}", xi=xi, regularization=r) for xi in XI_GRID for r in REG_GRID]
    res = walk_forward(matches, mask, forecasters)
    grid = []
    for f in forecasters:
        p = res[f.name]
        grid.append({"xi": f.xi, "regularization": f.regularization,
                     "rps": float(_rps(p[cover]).mean())})
    grid = pd.DataFrame(grid).sort_values("rps").reset_index(drop=True)
    ab.grids["xi_reg"] = grid
    bx, br = float(grid.iloc[0]["xi"]), float(grid.iloc[0]["regularization"])
    tuned = res[f"dc_xi{bx}_reg{br}"]
    r_c, r_b, d = _compare(tuned, base, cover)
    kept = r_c < r_b
    ab.steps.append(Step("Tune xi and regularisation",
                         f"grid of {len(XI_GRID)} xi x {len(REG_GRID)} L2 strengths; best xi={bx:g}, "
                         f"regularisation={br:g}", r_c, r_b, int(cover.sum()), d, kept))
    cfg = {"model": "dixon_coles", "xi": bx if kept else 0.0019, "regularization": br if kept else 0.0}
    best = tuned if kept else base
    log(f"step1 xi={bx} reg={br} rps={r_c:.5f} vs {r_b:.5f}")

    # Step 2 -- newly promoted teams (now every validation match).
    fs = [dc("dc_average", xi=cfg["xi"], regularization=cfg["regularization"], new_teams="average")]
    fs += [dc(f"dc_prior{w:g}", xi=cfg["xi"], regularization=cfg["regularization"],
              new_teams="prior", prior_weight=w) for w in PRIOR_GRID]
    res = walk_forward(matches, mask, fs)
    allm = _covered(res["dc_average"])
    pg = pd.DataFrame([{"prior_weight": w, "rps": float(_rps(res[f"dc_prior{w:g}"][allm]).mean()),
                        "rps_promoted_only": float(_rps(res[f"dc_prior{w:g}"][allm & ~cover]).mean())}
                       for w in PRIOR_GRID]).sort_values("rps").reset_index(drop=True)
    avg = res["dc_average"]
    pg = pd.concat([pd.DataFrame([{"prior_weight": "none (average team)",
                                   "rps": float(_rps(avg[allm]).mean()),
                                   "rps_promoted_only": float(_rps(avg[allm & ~cover]).mean())}]), pg],
                   ignore_index=True)
    ab.grids["promoted"] = pg
    bw = float(pg[pg["prior_weight"] != "none (average team)"].iloc[0]["prior_weight"])
    prior = res[f"dc_prior{bw:g}"]
    r_c, r_b, d = _compare(prior, avg, allm)
    kept = r_c < r_b
    ab.steps.append(Step("Promoted-team prior",
                         f"promoted teams shrunk towards the mean strength of the teams they replace "
                         f"(weight {bw:g}); reference treats them as an average team. All "
                         f"{int(allm.sum())} validation matches.", r_c, r_b, int(allm.sum()), d, kept,
                         note=f"{int((allm & ~cover).sum())} matches involve a team with <10 matches"))
    cfg.update(new_teams="prior" if kept else "average", prior_weight=bw if kept else 0.0)
    best = prior if kept else avg
    best_cfg = dict(cfg)
    log(f"step2 prior w={bw} rps={r_c:.5f} vs average {r_b:.5f}")
    full = allm  # every later step is scored on all validation matches

    # Step 3a -- boosted model on Elo + pi-ratings.
    feats = build_features(matches, elo_k, elo_hfa)
    res = walk_forward(matches, mask, [Boosted(features=feats, feature_set="ratings", name="boost_ratings"),
                                       Boosted(features=feats, feature_set="ratings+rest",
                                               name="boost_ratings_rest")])
    b1, b2 = res["boost_ratings"], res["boost_ratings_rest"]
    r_c, r_b, d = _compare(b1, best, full)
    kept = r_c < r_b
    ab.steps.append(Step("(a) Boosted model on Elo + pi-ratings",
                         "XGBoost (300 trees, depth 3) on pre-match Elo and pi-ratings, refitted weekly; "
                         "compared with the current best model", r_c, r_b, int(full.sum()), d, kept))
    if kept:
        best, best_cfg = b1, {"model": "boosted", "feature_set": "ratings"}
    log(f"step3a boosted ratings rps={r_c:.5f} vs {r_b:.5f}")

    # Step 3b -- expected goals: not tried (see note).
    ab.steps.append(Step("(b) Expected goals (Understat)", "not tried", float("nan"), float("nan"), 0,
                         {}, False, note=XG_NOTE))

    # Step 3c -- rest days and congestion, added to the boosted model.
    r_c, r_b, d = _compare(b2, b1, full)
    kept_vs_boost = r_c < r_b
    r_c2, r_best, d2 = _compare(b2, best, full)
    kept = r_c2 < r_best
    ab.steps.append(Step("(c) Rest days and fixture congestion",
                         "days since last league match, league matches in the previous 14 days, added to "
                         f"the boosted model (vs boosted without them: {r_c:.4f} vs {r_b:.4f}); compared "
                         "with the current best model", r_c2, r_best, int(full.sum()), d2, kept,
                         note="league matches only; cup and European fixtures are not in the data"))
    if kept:
        best, best_cfg = b2, {"model": "boosted", "feature_set": "ratings+rest"}
    boost_best, boost_cfg = (b2, "ratings+rest") if kept_vs_boost else (b1, "ratings")
    log(f"step3c rest rps={r_c2:.5f} vs best {r_best:.5f}")

    # Step 3d -- blend of Dixon-Coles and the better boosted model.
    dc_best = prior if cfg["new_teams"] == "prior" else avg
    bg = []
    for w in BLEND_GRID:
        bl = blend(dc_best, boost_best, w)
        bg.append({"w_dixon_coles": w, "rps": float(_rps(bl[full]).mean())})
    bg = pd.DataFrame(bg)
    ab.grids["blend"] = bg
    bw_ = float(bg.sort_values("rps").iloc[0]["w_dixon_coles"])
    bl = blend(dc_best, boost_best, bw_)
    r_c, r_b, d = _compare(bl, best, full)
    kept = r_c < r_b and 0 < bw_ < 1
    ab.steps.append(Step("(d) Blend of Dixon-Coles and boosted",
                         f"w * Dixon-Coles + (1 - w) * boosted ({boost_cfg}); w = {bw_:g} chosen on "
                         "validation (one parameter)", r_c, r_b, int(full.sum()), d, kept))
    if kept:
        best = bl
        best_cfg = {"model": "blend", "w": bw_, "a": dict(cfg),
                    "b": {"model": "boosted", "feature_set": boost_cfg}}
    log(f"step3d blend w={bw_} rps={r_c:.5f} vs {r_b:.5f}")

    ab.selected = best_cfg
    ab.preds["selected"] = best
    return ab


XG_NOTE = ("Understat publishes no terms of use or API and serves no robots.txt; access would mean scraping "
           "data embedded in its pages. Its La Liga coverage starts in 2014-15, so 2012-13 and 2013-14 of the "
           "validation window have no xG. football-data's own HxG/AxG columns exist only for 2026-27 (inside "
           "the sealed test window). Not tried.")
