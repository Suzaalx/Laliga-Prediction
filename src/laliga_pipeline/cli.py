"""Build the data artifacts the backend reads.

    python -m laliga_pipeline.cli --data_dir data --out_dir artifacts

Writes:
    matches_clean.csv     validated played matches (canonical team IDs, odds kept)
    team_form.csv         per-team pre-match form (earlier matches only)
    matches_features.csv  matches with H_/A_/diff_ pre-match features

Evaluation is separate: python -m laliga_pipeline.evaluate
"""
import argparse
import logging
from pathlib import Path

from .features import create_feature_pipeline, rolling_form, to_long
from .loaders import load_all
from .logging_conf import setup_logging


def main(argv=None):
    p = argparse.ArgumentParser(description="Build data artifacts")
    p.add_argument("--data_dir", type=Path, default=Path("data"))
    p.add_argument("--out_dir", type=Path, default=Path("artifacts"))
    p.add_argument("--windows", type=int, nargs="+", default=[5, 10])
    a = p.parse_args(argv)
    setup_logging()
    log = logging.getLogger("laliga_pipeline")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_all(a.data_dir)
    df.to_csv(a.out_dir / "matches_clean.csv", index=False)
    log.info("Loaded %d matches across %d seasons", len(df), df["Season"].nunique())

    long = to_long(df)
    form = rolling_form(long, a.windows).merge(long[["match", "team", "Date"]], on=["match", "team"])
    form.to_csv(a.out_dir / "team_form.csv", index=False)
    create_feature_pipeline(df, a.windows).to_csv(a.out_dir / "matches_features.csv", index=False)
    log.info("Wrote artifacts to %s", a.out_dir)


if __name__ == "__main__":
    main()
