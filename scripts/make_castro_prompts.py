"""Create the Castro evaluation prompts as a CSV in data/processed/castro/."""

import argparse

from typicality_linearity.castro_prompts import write_eval_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--norms", default="data/raw/castro/castro2021_norms.csv")
    parser.add_argument("--eval-out", default="data/processed/castro/castro_eval.csv")
    args = parser.parse_args()

    path = write_eval_suite(args.norms, args.eval_out)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
