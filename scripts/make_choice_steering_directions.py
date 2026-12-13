"""Make the steering directions of the choice steering experiment.

Run from the repository root:

    uv run python scripts/make_choice_steering_directions.py <path to config.yaml>

This reads the activation cache only (it does not load the model) and
writes directions.path (npz) and the same path with .json.
"""

import argparse

from typicality_linearity.choice_steering_experiment import (
    load_config,
    make_directions,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    args = parser.parse_args()

    config = load_config(args.config)
    path = make_directions(config, args.config)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
