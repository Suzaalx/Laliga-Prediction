"""Generate docs/RESULTS.md: walk-forward evaluation against baselines.

Usage:
    python -m laliga_pipeline.evaluate --data-dir data            # validation window
    python -m laliga_pipeline.evaluate --data-dir data --unseal-test

The test window stays sealed (not even predicted) unless --unseal-test is
given. It is meant to be opened once, after every model choice has been made on
the validation window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import elo_ratings
from .loaders import load_all
from .metrics import SCORES, block_bootstrap_diff, calibration, expected_calibration_error, summarise
from .walkforward import WINDOWS, DixonColes, Elo, Frequency, Market, in_window, tune_elo, walk_forward

PRIMARY = "dixon_coles"
MIN_BIN = 20  # calibration bins with fewer forecasts are not plotted
BASELINES = ["frequency", "elo", "market"]
COLORS = {"dixon_coles": "#257de0", "elo": "#f47230", "market": "#00b894"}  # validated slots 1-3
LABELS = {"dixon_coles": "Dixon-Coles", "frequency": "Historical frequency",
          "elo": "Elo + ordered logit", "market": "Market (de-vigged odds)"}


def default_forecasters(matches: pd.DataFrame, elo_k: float, elo_hfa: float) -> list:
    return [DixonColes(), Frequency(),
            Elo(ratings=elo_ratings(matches, k=elo_k, home_adv=elo_hfa), home_adv=elo_hfa),
            Market()]


def _probs(df):
    return df[["pH", "pD", "pA"]].to_numpy()


def common_rows(preds: dict) -> pd.Series:
    ok = None
    for name, df in preds.items():
        m = df[["pH", "pD", "pA"]].notna().all(axis=1)
        ok = m if ok is None else ok & m
    return ok


def score_tables(preds: dict, ok: pd.Series):
    """Overall and per-season summaries on the common matches."""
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
            x = [r["mean_forecast"] for r in rows]
            y = [r["observed"] for r in rows]
            ax.plot(x, y, color=color, lw=2, marker="o", ms=5, label=LABELS[name], zorder=2,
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


def _fmt(x, nd=4):
    return f"{x:.{nd}f}"


def _ci(r, nd=4):
    return f"{r['mean']:+.{nd}f} [{r['ci_low']:+.{nd}f}, {r['ci_high']:+.{nd}f}]"


def render(window: str, preds: dict, ok: pd.Series, overall: pd.DataFrame, per_season: pd.DataFrame,
           comp: pd.DataFrame, elo_grid: pd.DataFrame, manifest_sha: str, n_total: int,
           odds_used: pd.Series, figure: str, extra_sections: list[str] = ()) -> str:
    lo, hi = WINDOWS[window]
    L = []
    L += ["# Results", "",
          "Generated by `python -m laliga_pipeline.evaluate --data-dir data`. Do not edit by hand.", "",
          f"Data: football-data.co.uk SP1, manifest sha256 `{manifest_sha[:16]}`.", ""]
    L += ["## Method", "",
          "- **Walk-forward.** Every match is predicted by a model fitted only on matches dated before "
          "that calendar week (Mon-Sun). There is no round number in the data, so a week stands in for "
          "a matchweek.",
          "- **Windows.** Elo constants tuned on 2005-06 to 2011-12. Validation (all model choices): "
          "2012-13 to 2020-21. Test: 2021-22 onwards, **sealed** until the final model is fixed.",
          "- **Scores.** Ranked probability score (RPS, primary; lower is better), log loss (natural log), "
          "multi-class Brier, and expected calibration error (ECE, 10 bins per outcome).",
          "- **Identical matches.** All models are scored on the same matches: those every model could "
          "forecast. Dixon-Coles cannot forecast a team with fewer than 10 matches in its training "
          "window (mostly newly promoted teams early in a season); those matches are excluded for every "
          "model and counted below.",
          "- **Differences** are model minus baseline (negative = Dixon-Coles better), with 95% "
          "intervals from a bootstrap that resamples whole weeks (2,000 resamples).", ""]
    L += ["## Models", "",
          "| Model | Description |", "|---|---|",
          "| Dixon-Coles | Poisson goals with the standard low-score correction; time decay "
          "xi = 0.0019/day (Dixon & Coles 1997: 0.0065 per half-week); no regularisation; last 5 "
          "years of matches; teams need 10 matches. Not tuned. |",
          "| Historical frequency | Share of home wins, draws and away wins in all earlier matches. |",
          f"| Elo + ordered logit | Elo with K = {elo_grid.iloc[0]['k']:g}, home advantage "
          f"{elo_grid.iloc[0]['home_adv']:g} points (best of the grid below); ratings mapped to "
          "H/D/A by an ordered logit refitted weekly on the last 5 years. Entering teams start at the "
          "mean rating of the teams they replace. |",
          "| Market | Closing odds de-vigged proportionally (1/odds normalised). Pinnacle closing where "
          "available, else market-average closing, else pre-closing prices. A benchmark, not a model "
          "input. |", ""]
    L += [f"## Validation window ({lo} to {hi})", "",
          f"Matches in window: {n_total}. Scored by every model: {int(ok.sum())}. "
          f"Excluded (Dixon-Coles had no parameters for a team): {n_total - int(ok.sum())}.", "",
          "Odds source used for the market baseline on scored matches: "
          + ", ".join(f"{k} {v}" for k, v in odds_used.items()) + ".", "",
          "### Overall", "",
          "| Model | n | RPS | Log loss | Brier | ECE |", "|---|---|---|---|---|---|"]
    for _, r in overall.sort_values("rps").iterrows():
        L.append(f"| {LABELS.get(r['model'], r['model'])} | {r['n']} | {_fmt(r['rps'])} | "
                 f"{_fmt(r['log_loss'])} | {_fmt(r['brier'])} | {_fmt(r['ece'])} |")
    L += ["", "### Dixon-Coles minus baseline", "",
          "| Baseline | RPS difference [95% CI] | Log-loss difference [95% CI] |", "|---|---|---|"]
    for other in comp["vs"].unique():
        c = comp[comp["vs"] == other].set_index("metric")
        L.append(f"| {LABELS.get(other, other)} | {_ci(c.loc['rps'])} | {_ci(c.loc['log_loss'])} |")
    for metric, label in (("rps", "RPS"), ("log_loss", "Log loss"), ("brier", "Brier")):
        piv = per_season.pivot(index="season", columns="model", values=metric)
        n = per_season[per_season["model"] == PRIMARY].set_index("season")["n"]
        cols = [c for c in [PRIMARY, *BASELINES] if c in piv.columns] + \
               [c for c in piv.columns if c not in [PRIMARY, *BASELINES]]
        L += ["", f"### {label} per season", "",
              "| Season | n | " + " | ".join(LABELS.get(c, c) for c in cols) + " |",
              "|---|---|" + "---|" * len(cols)]
        for season, row in piv.iterrows():
            L.append(f"| {season} | {n[season]} | " + " | ".join(_fmt(row[c]) for c in cols) + " |")
    L += ["", "### Calibration", "", f"![Calibration on the validation window]({figure})", "",
          "Each point is a bin of forecasts: mean forecast probability against how often that outcome "
          "happened. Points on the dashed diagonal are perfectly calibrated. Bins with fewer than "
          f"{MIN_BIN} forecasts are not plotted (they are still counted in ECE).", ""]
    L += ["## Elo tuning (2005-06 to 2011-12, walk-forward RPS)", "",
          "Home advantage only enters the rating updates: the ordered logit's cut-points absorb a "
          "constant shift in the rating difference, so it barely changes RPS.", "",
          "| K | Home advantage | RPS |", "|---|---|---|"]
    for _, r in elo_grid.head(8).iterrows():
        L.append(f"| {r['k']:g} | {r['home_adv']:g} | {_fmt(r['rps'], 5)} |")
    L += [""]
    L += list(extra_sections)
    if window == "validation":
        L += ["## Test window", "", "Sealed. It is predicted and scored once, after all model choices "
              "are fixed on the validation window (`--unseal-test`).", ""]
    return "\n".join(L)


def run(data_dir: Path, out: Path, window: str = "validation") -> dict:
    warnings.filterwarnings("ignore", message="Optimization did not converge")
    matches = load_all(data_dir)
    manifest_sha = hashlib.sha256((data_dir / "raw" / "MANIFEST.json").read_bytes()).hexdigest()
    elo_grid = tune_elo(matches)
    best = elo_grid.iloc[0]
    mask = in_window(matches, window)
    preds = walk_forward(matches, mask, default_forecasters(matches, best["k"], best["home_adv"]))
    seconds = preds.pop("_seconds")
    ok = common_rows(preds)
    overall, per_season = score_tables(preds, ok)
    comp = comparisons(preds, ok)
    from .baselines import market_probs
    _, used = market_probs(matches[mask].set_index("MatchId").loc[preds[PRIMARY]["MatchId"][ok]])
    odds_used = pd.Series(used).value_counts()
    fig_rel = f"figures/calibration_{window}.png"
    calibration_figure(preds, ok, out.parent / fig_rel, f"Calibration, {window} window")
    md = render(window, preds, ok, overall, per_season, comp, elo_grid, manifest_sha,
                int(mask.sum()), odds_used, fig_rel)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md + "\n")
    pred_dir = Path("artifacts") / "predictions" / window
    pred_dir.mkdir(parents=True, exist_ok=True)
    for name, df in preds.items():
        df.to_csv(pred_dir / f"{name}.csv", index=False)
    return {"overall": overall, "comparisons": comp, "seconds": seconds}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("docs/RESULTS.md"))
    p.add_argument("--unseal-test", action="store_true",
                   help="also predict and score the sealed test window")
    a = p.parse_args(argv)
    res = run(a.data_dir, a.out, "validation")
    print(res["overall"].to_string(index=False))
    print(json.dumps({k: round(v, 1) for k, v in res["seconds"].items()}))
    if a.unseal_test:
        res = run(a.data_dir, a.out.with_name("RESULTS_TEST.md"), "test")
        print(res["overall"].to_string(index=False))


if __name__ == "__main__":
    main()
