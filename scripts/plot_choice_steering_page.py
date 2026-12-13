"""Write the HTML page of a choice steering run.

Run from the repository root:

    uv run python scripts/plot_choice_steering_page.py <run folder> \
        --out experiments/full_sweep_1_5/choice-steering/choice_steering.html

The run folder (of choice_steering_experiment.py) must contain config.yaml,
metadata.json, summary.csv and items.csv. The page is also written to the
run folder.
"""

import argparse
from pathlib import Path

from typicality_linearity.choice_steering_page import write_html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--out", default=None)
    parser.add_argument("--name", default="choice_steering.html")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    path = write_html(run_dir, run_dir / args.name)
    print(f"Wrote {path}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_html(run_dir, out)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
