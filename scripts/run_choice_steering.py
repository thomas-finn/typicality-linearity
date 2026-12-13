"""Run the choice steering experiment from a config file.

Run from the repository root:

    uv run python scripts/run_choice_steering.py <path to config.yaml>

This loads the model. Make the directions first with
scripts/make_choice_steering_directions.py. --categories runs only some
categories (for a short timing test).
"""

import argparse

from typicality_linearity.choice_steering_experiment import load_config, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--categories", nargs="+", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    run_dir = run(config, args.config, categories_subset=args.categories)
    print(f"Wrote results to {run_dir}")


if __name__ == "__main__":
    main()
