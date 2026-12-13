"""Run the few-shot typicality choice experiment from a config file.

Run from the repository root:

    uv run python scripts/run_choice_typicality.py <path to config.yaml>

This loads the model.
"""

import argparse

from typicality_linearity.choice_typicality_experiment import load_config, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    args = parser.parse_args()

    config = load_config(args.config)
    run_dir = run(config, args.config)
    print(f"Wrote results to {run_dir}")


if __name__ == "__main__":
    main()
