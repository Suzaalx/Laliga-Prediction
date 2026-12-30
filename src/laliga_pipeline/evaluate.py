"""Generate docs/RESULTS.md: model development and walk-forward results.

Usage:
    python -m laliga_pipeline.evaluate --data-dir data                 # validation only
    python -m laliga_pipeline.evaluate --data-dir data --unseal-test   # also the test window

The test window is not predicted at all unless --unseal-test is given. It is
opened once, after every model choice has been fixed on the validation window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import elo_ratings, market_probs
from .boosted import build_features
from .experiments import run_ablation, make_forecaster
from .loaders import load_all
from .metrics import SCORES, block_bootstrap_diff, calibration, expected_calibration_error, summarise
from .model_config import ELO_HOME_ADV, ELO_K, FINAL_MODEL, MODEL_VERSION
from .walkforward import WINDOWS, Elo, Frequency, Market, in_window, tune_elo, walk_forward

PRIMARY = "final"
BASELINES = ["frequency", "elo", "market"]
MIN_BIN = 20  # calibration bins with fewer forecasts are not plotted
COLORS = {"final": "#257de0", "elo": "#f47230", "market": "#00b894"}  # validated slots 1-3
LABELS = {"final": "Final model", "frequency": "Historical frequency",
          "elo": "Elo + ordered logit", "market": "Market (de-vigged odds)",
          "dc_untuned": "Dixon-Coles, untuned"}


def _probs(df):
    return df[["pH", "pD", "pA"]].to_numpy()


def common_rows(preds: dict) -> pd.Series:
    ok = None
    for df in preds.values():
        m = df[["pH", "pD", "pA"]].notna().all(axis=1)
        ok = m if ok is None else ok & m
    return ok


def score_tables(preds: dict, ok: pd.Series):
    overall, per_season = [], []
    for name, df in preds.items():
        d = df[ok]
        s = summarise(_probs(d), d["y"].values)
        s["ece"] = expected_calibration_error(_probs(d), d["y"].values)
        overall.append({"model": name, **s})
        for season, g in d.groupby("Season"):
            per_season.append({"model": name, "season": season, **summarise(_probs(g), g["y"].values)})
    return pd.DataFrame(overall), pd.DataFrame(per_season)


def comparisons(preds: dict, ok: pd.Series, primary=PRIMARY, others=BASELINES) -> pd.DataFrame:
    rows = []
    a = preds[primary][ok]
    for other in others:
        b = preds[other][ok]
        for metric in ("rps", "log_loss"):
            f = SCORES[metric]
            r = block_bootstrap_diff(f(_probs(a), a["y"].values), f(_probs(b), b["y"].values),
                                     a["week"].values)
            rows.append({"vs": other, "metric": metric, **r})
    return pd.DataFrame(rows)


def calibration_figure(preds: dict, ok: pd.Series, path: Path, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, outcome in zip(axes, ["home", "draw", "away"]):
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--", zorder=1)
        for name, color in COLORS.items():
            d = preds[name][ok]
            rows = [r for r in calibration(_probs(d), d["y"].values)
                    if r["outcome"] == outcome and r["n"] >= MIN_BIN]
            ax.plot([r["mean_forecast"] for r in rows], [r["observed"] for r in rows], color=color,
                    lw=2, marker="o", ms=5, label=LABELS[name], zorder=2,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_title(f"P({outcome})", color="#191919", fontsize=11)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Mean forecast probability in bin", color="#666666", fontsize=9)
        ax.grid(color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#cccccc")
        ax.tick_params(colors="#666666", labelsize=8)
    axes[0].set_ylabel("Observed frequency", color="#666666", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(title, color="#191919", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def _f(x, nd=4):
    return "-" if x != x else f"{x:.{nd}f}"


def _ci(r, nd=4):
    return f"{r['mean']:+.{nd}f} [{r['ci_low']:+.{nd}f}, {r['ci_high']:+.{nd}f}]"


def window_section(title: str, window: str, preds: dict, matches: pd.DataFrame, mask: pd.Series,
                   fig_rel: str, out_dir: Path) -> list[str]:
    ok = common_rows(preds)
    overall, per_season = score_tables(preds, ok)
    comp = comparisons(preds, ok)
    sub = matches[mask].set_index("MatchId").loc[preds[PRIMARY]["MatchId"][ok]]
    _, used = market_probs(sub)
    odds_used = pd.Series(used).value_counts()
    calibration_figure(preds, ok, out_dir / fig_rel, f"Calibration, {window} window")
    lo, hi = WINDOWS[window]
    hi = matches[mask]["Season"].max() if hi.startswith("9999") else hi
    L = [f"## {title} ({lo} to {hi})", "",
         f"Matches in window: {int(mask.sum())}. Scored by every model: {int(ok.sum())} "
         f"(excluded: {int(mask.sum()) - int(ok.sum())}, matches without bookmaker odds or a forecast).", "",
         "Market odds source on scored matches: " + ", ".join(f"{k} {v}" for k, v in odds_used.items()) + ".",
         "", "| Model | n | RPS | Log loss | Brier | ECE |", "|---|---|---|---|---|---|"]
    for _, r in overall.sort_values("rps").iterrows():
        L.append(f"| {LABELS.get(r['model'], r['model'])} | {r['n']} | {_f(r['rps'])} | "
                 f"{_f(r['log_loss'])} | {_f(r['brier'])} | {_f(r['ece'])} |")
    L += ["", "Final model minus baseline (negative = final model better), 95% week-block bootstrap:", "",
          "| Baseline | RPS difference [95% CI] | Log-loss difference [95% CI] |", "|---|---|---|"]
    for other in comp["vs"].unique():
        c = comp[comp["vs"] == other].set_index("metric")
        L.append(f"| {LABELS.get(other, other)} | {_ci(c.loc['rps'])} | {_ci(c.loc['log_loss'])} |")
    piv = per_season.pivot(index="season", columns="model", values="rps")
    n = per_season[per_season["model"] == PRIMARY].set_index("season")["n"]
    cols = [c for c in [PRIMARY, *BASELINES] if c in piv.columns]
    L += ["", "RPS per season:", "", "| Season | n | " + " | ".join(LABELS[c] for c in cols) + " |",
          "|---|---|" + "---|" * len(cols)]
    for season, row in piv.iterrows():
        L.append(f"| {season} | {n[season]} | " + " | ".join(_f(row[c]) for c in cols) + " |")
    L += ["", f"![Calibration, {window} window]({fig_rel})", "",
          "Each point is a bin of forecasts: mean forecast probability against how often that outcome "
          f"happened; the dashed diagonal is perfect calibration. Bins with fewer than {MIN_BIN} forecasts "
          "are not plotted (they still count in ECE).", ""]
    return L


def ablation_section(ab) -> list[str]:
    L = ["## Model development (validation window, one change at a time)", "",
         "Each candidate is kept only if its validation RPS is lower than the current best on the same "
         "matches. Differences are candidate minus current best with a 95% week-block bootstrap interval. "
         "Validation results for kept steps are optimistic, because the choices were made on these "
         "matches; the test window below is the unbiased check.", "",
         "| Step | What changed | n | RPS | RPS before | Difference [95% CI] | Kept |",
         "|---|---|---|---|---|---|---|"]
    for s in ab.steps:
        diff = _ci(s.delta, 5) if s.delta else "-"
        note = f" ({s.note})" if s.note else ""
        L.append(f"| {s.name} | {s.description}{note} | {s.n or '-'} | {_f(s.rps, 5)} | "
                 f"{_f(s.baseline_rps, 5)} | {diff} | {'yes' if s.kept else 'no'} |")
    g = ab.grids["xi_reg"]
    L += ["", "Time decay and L2 grid (RPS, matches Dixon-Coles can cover):", "",
          "| xi \\ L2 | " + " | ".join(f"{r:g}" for r in sorted(g["regularization"].unique())) + " |",
          "|---|" + "---|" * g["regularization"].nunique()]
    for xi in sorted(g["xi"].unique()):
        row = g[g["xi"] == xi].set_index("regularization")["rps"]
        L.append(f"| {xi:g} | " + " | ".join(_f(row[r], 5) for r in sorted(row.index)) + " |")
    pg = ab.grids["promoted"]
    L += ["", "Promoted-team handling (RPS on all validation matches, and on matches involving a team "
          "with fewer than 10 matches in the training window):", "",
          "| Prior weight | RPS all | RPS those matches |", "|---|---|---|"]
    for _, r in pg.iterrows():
        L.append(f"| {r['prior_weight']} | {_f(r['rps'], 5)} | {_f(r['rps_promoted_only'], 5)} |")
    bg = ab.grids["blend"]
    L += ["", "Blend weight on Dixon-Coles (RPS):", "",
          "| w | " + " | ".join(f"{w:g}" for w in bg["w_dixon_coles"]) + " |",
          "|---|" + "---|" * len(bg),
          "| RPS | " + " | ".join(_f(r, 5) for r in bg["rps"]) + " |", ""]
    return L


def run(data_dir: Path, out: Path, unseal_test: bool = False, log=print) -> dict:
    warnings.filterwarnings("ignore", message="Optimization did not converge")
    matches = load_all(data_dir)
    manifest_sha = hashlib.sha256((data_dir / "raw" / "MANIFEST.json").read_bytes()).hexdigest()

    elo_grid = tune_elo(matches)
    if (elo_grid.iloc[0]["k"], elo_grid.iloc[0]["home_adv"]) != (ELO_K, ELO_HOME_ADV):
        raise SystemExit(f"model_config ELO_K/ELO_HOME_ADV ({ELO_K}, {ELO_HOME_ADV}) differ from the "
                         f"tuning result {elo_grid.iloc[0].to_dict()}")
    ab = run_ablation(matches, ELO_K, ELO_HOME_ADV, log=log)
    if ab.selected != FINAL_MODEL:
        raise SystemExit(f"model_config.FINAL_MODEL differs from the ablation's selection:\n"
                         f"  config:   {FINAL_MODEL}\n  selected: {ab.selected}")

    elo = elo_ratings(matches, k=ELO_K, home_adv=ELO_HOME_ADV)
    baselines = [Frequency(), Elo(ratings=elo, home_adv=ELO_HOME_ADV), Market()]
    vmask = in_window(matches, "validation")
    vpreds = walk_forward(matches, vmask, baselines)
    vpreds.pop("_seconds")
    vpreds = {PRIMARY: ab.preds["selected"], **vpreds}

    L = ["# Results", "",
         "Generated by `python -m laliga_pipeline.evaluate --data-dir data"
         + (" --unseal-test" if unseal_test else "") + "`. Do not edit by hand.", "",
         f"Data: football-data.co.uk SP1, manifest sha256 `{manifest_sha[:16]}`. "
         f"Model version `{MODEL_VERSION}`.", "",
         "## Method", "",
         "- **Walk-forward.** Every match is predicted by models fitted only on matches dated before that "
         "calendar week (Mon-Sun); the data has no round number, so a week stands in for a matchweek.",
         "- **Windows.** Elo constants tuned on 2005-06 to 2011-12. Validation (all model choices): "
         "2012-13 to 2020-21. Test: 2021-22 onwards, opened once after the final model was fixed.",
         "- **Scores.** Ranked probability score (RPS, primary; lower is better), log loss (natural log), "
         "multi-class Brier, expected calibration error (ECE, 10 bins per outcome).",
         "- **Identical matches.** Within a table every model is scored on the same matches.",
         "- **Intervals** are 95% bootstrap intervals resampling whole weeks (2,000 resamples).", "",
         "## Final model", "",
         f"`{json.dumps(FINAL_MODEL)}`", "",
         f"{FINAL_MODEL['w']:g} x Dixon-Coles (time decay xi = {FINAL_MODEL['a']['xi']:g}/day, L2 "
         f"{FINAL_MODEL['a']['regularization']:g} on team strengths, newly promoted teams shrunk towards the "
         f"teams they replace with weight {FINAL_MODEL['a']['prior_weight']:g}, last 5 years of matches) + "
         f"{1 - FINAL_MODEL['w']:.1f} x an XGBoost classifier on pre-match Elo, pi-ratings and rest days."
         if FINAL_MODEL["model"] == "blend" else "", ""]
    L += ablation_section(ab)
    L += window_section("Validation window", "validation", vpreds, matches, vmask,
                        "figures/calibration_validation.png", out.parent)
    result = {"selected": ab.selected}
    if unseal_test:
        tmask = in_window(matches, "test")
        feats = build_features(matches, ELO_K, ELO_HOME_ADV)
        final = make_forecaster({**FINAL_MODEL, "name": PRIMARY}, matches, feats)
        tpreds = walk_forward(matches, tmask, [final, *baselines])
        tpreds.pop("_seconds")
        L += window_section("Test window", "test", tpreds, matches, tmask,
                            "figures/calibration_test.png", out.parent)
        ok = common_rows(tpreds)
        result["test"] = comparisons(tpreds, ok)
        pred_dir = Path("artifacts") / "predictions" / "test"
        pred_dir.mkdir(parents=True, exist_ok=True)
        for name, df in tpreds.items():
            df.to_csv(pred_dir / f"{name}.csv", index=False)
    else:
        L += ["## Test window", "", "Sealed: not predicted. It is opened once, after all model choices are "
              "fixed on the validation window (`--unseal-test`).", ""]
    L += ["## Elo tuning (2005-06 to 2011-12, walk-forward RPS)", "",
          "Home advantage only enters the rating updates: the ordered logit's cut-points absorb a constant "
          "shift in the rating difference, so it barely changes RPS.", "",
          "| K | Home advantage | RPS |", "|---|---|---|"]
    for _, r in elo_grid.head(8).iterrows():
        L.append(f"| {r['k']:g} | {r['home_adv']:g} | {_f(r['rps'], 6)} |")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    pred_dir = Path("artifacts") / "predictions" / "validation"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for name, df in vpreds.items():
        df.to_csv(pred_dir / f"{name}.csv", index=False)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("docs/RESULTS.md"))
    p.add_argument("--unseal-test", action="store_true", help="also predict and score the test window")
    a = p.parse_args(argv)
    res = run(a.data_dir, a.out, a.unseal_test)
    print(json.dumps(res["selected"]))
    if "test" in res:
        print(res["test"].to_string(index=False))


if __name__ == "__main__":
    main()
