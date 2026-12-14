"""One-sided tests of a choice steering run: does the mean score rise with
alpha for the probe, more than for the random directions?

Run from the repository root:

    uv run python scripts/choice_steering_one_sided.py <run folder>

Reads item_scores.npz and config.yaml (rosch_csv: the category of each
item) of the run, and writes one_sided.csv to the run folder. See
one_sided_rows in choice_steering_experiment.py.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from typicality_linearity.choice_steering_experiment import one_sided_rows
from typicality_linearity.global_pca_experiment import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--kind", default="score", choices=["score", "real", "nonce"])
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    with open(run_dir / "config.yaml") as f:
        config = yaml.safe_load(f)
    categories = [r["category"] for r in read_rows(config["rosch_csv"])]
    item_scores = np.load(run_dir / "item_scores.npz")
    if item_scores[args.kind].shape[1] != len(categories):
        raise SystemExit("item_scores.npz does not match rosch_csv")
    rows = one_sided_rows(item_scores, categories, args.kind)
    out = run_dir / (
        "one_sided.csv" if args.kind == "score" else f"one_sided_{args.kind}.csv"
    )
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = [k for k in rows[0] if k == "p_alphas" or k.startswith("p_antisym")]
    print(f"{'scope':10} " + " ".join(f"{k:>16}" for k in keys))
    for row in rows:
        print(f"{row['scope']:10} " + " ".join(f"{row[k]:16.2f}" for k in keys))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
