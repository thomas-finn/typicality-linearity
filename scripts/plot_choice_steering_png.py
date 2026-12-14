"""Write the PNG of a choice steering run (the score against alpha).

Run from the repository root:

    uv run python scripts/plot_choice_steering_png.py <run folder> \
        --out experiments/full_sweep_1_5/choice-steering/images/choice_steering_L16.png

The run folder (of choice_steering_experiment.py) must contain config.yaml
and summary.csv. With significance.csv (2 or more random directions), the
figure has the null region of the random directions and marks the
significant probe points.

With --per-category METRIC (spearman, pearson, slope or mean), the figure
has one panel per category for that metric instead (needs significance.csv).
"""

import argparse
import csv
from pathlib import Path

import yaml

from typicality_linearity.choice_steering_experiment import STEER_TEXT, steer_position
from typicality_linearity.choice_steering_plot import (
    save_alpha_figure,
    save_category_figure,
)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--ambiguity", default=None)
    parser.add_argument("--per-category", default=None, metavar="METRIC")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    with open(run_dir / "config.yaml") as f:
        config = yaml.safe_load(f)
    summary = read_csv(run_dir / "summary.csv")
    significance = None
    if (run_dir / "significance.csv").exists():
        significance = read_csv(run_dir / "significance.csv")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.per_category:
        if significance is None:
            raise SystemExit("--per-category needs significance.csv in the run")
        save_category_figure(
            significance,
            out,
            ambiguity=args.ambiguity or config["ambiguity"][0],
            model_name=config["model"].split("/")[-1],
            layer=config["layer"],
            metric=args.per_category,
            steer_text=STEER_TEXT[steer_position(config)],
        )
        print(f"Wrote {out}")
        return
    save_alpha_figure(
        summary,
        out,
        ambiguity=args.ambiguity or config["ambiguity"][0],
        model_name=config["model"].split("/")[-1],
        layer=config["layer"],
        significance=significance,
        steer_text=STEER_TEXT[steer_position(config)],
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
