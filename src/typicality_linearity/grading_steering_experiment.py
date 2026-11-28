"""Grading steering experiment: how does steering along a typicality
direction change the score the model gives to an item?

Prompts: one prompt for each Rosch item, made from the template (see
steering_experiment.make_context), for example

    How good of an example of a fruit is an apple? The score between
    1 (typical) and 7 (atypical) would be BLANK

The context is the text before BLANK, with the space (see grading_steering.py).
At the last token of the context we read the log-prob of each score (log-softmax
over the full vocabulary). One forward pass gives all scores.

Directions, steering and controls are the same as in the pole steering
experiment (see pole_steering_experiment.py).

Read-outs for each item:
- expected score: sum of score x p(score), with p normalised over the scores
- score mass: the total probability of the scores (not normalised)

Outputs go in `<output_dir>/<run_id>/`:
- config.yaml, metadata.json, directions.npz, direction_cosines.csv
- items.csv: one row per item, with its context, steered token and norm
- results.csv: one row per direction, steering constant and item, with the
  log-prob of each score (columns logprob_1 ... logprob_7)
- summary.csv: one row per direction, steering constant and item set (all
  items, or without the core ambiguous items), with the mean expected score,
  its mean change from alpha 0, the fraction of items whose expected score
  goes up, the mean score mass and the Spearman correlation of the expected
  score with typicality
- <html_name>: the page (see grading_steering_plot.py)
"""

import traceback

import numpy as np
import yaml
from scipy.stats import spearmanr

from typicality_linearity.global_probe_experiment import AMBIGUITY_COLUMNS
from typicality_linearity.grading_steering import (
    check_score_context,
    expected_score,
    score_mass,
    score_token_ids,
)
from typicality_linearity.grading_steering_plot import write_html
from typicality_linearity.pole_steering_experiment import (
    copy_page,
    get_model,
    prepare_directions,
    start_run,
    sweep,
)
from typicality_linearity.run_metadata import now_utc, set_seed, write_metadata
from typicality_linearity.steering_experiment import BLANK, read_items, write_csv

REQUIRED_KEYS = (
    "experiment",
    "title",
    "model",
    "prompts_csv",
    "template",
    "scores",
    "cat_contrast_csv",
    "item_contrast_csv",
    "nonce_csv",
    "prompt_columns",
    "activation_types",
    "layers",
    "position",
    "activation_cache_dir",
    "layer",
    "direction_ambiguity",
    "n_groups",
    "steering_constants",
    "n_random_directions",
    "batch_size",
    "device",
    "dtype",
    "prefix_token",
    "seed",
    "categories",
    "max_rows",
    "output_dir",
    "html_name",
    "copy_html_to",
)

ITEM_SETS = ("all", "no_core")


def load_config(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    check_config(config)
    return config


def check_config(config):
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"Missing config keys: {missing}")
    if config["template"].count(BLANK) != 1:
        raise ValueError(f"The template must contain {BLANK} once")
    if not config["template"].split(BLANK)[0].endswith(" "):
        raise ValueError("BLANK must follow a space")
    if config["layer"] not in config["layers"]:
        raise ValueError(f"layer {config['layer']} is not in layers")
    if config["direction_ambiguity"] not in AMBIGUITY_COLUMNS:
        raise ValueError(
            f"Unknown direction_ambiguity {config['direction_ambiguity']!r}"
        )
    if 0.0 not in [float(c) for c in config["steering_constants"]]:
        raise ValueError("steering_constants must contain 0 (no steering)")
    scores = config["scores"]
    if not all(isinstance(s, int) and not isinstance(s, bool) for s in scores):
        raise ValueError(f"Scores must be integers: {scores}")
    if len(set(scores)) != len(scores) or len(scores) < 2:
        raise ValueError(f"Scores must be at least 2 different integers: {scores}")


def read_grading_items(config):
    """Return the items. The context keeps the space before BLANK."""
    items = read_items(config)
    for item in items:
        item["context"] = item["context"] + " "
    return items


def score_labels(config):
    return [str(s) for s in config["scores"]]


def item_read_outs(config, rows):
    """Return {(direction, constant): {(item, category): (expected score, mass)}}."""
    labels = score_labels(config)
    log_probs = np.array([[row[f"logprob_{s}"] for s in labels] for row in rows])
    expected = expected_score(log_probs, config["scores"])
    mass = score_mass(log_probs)
    out = {}
    for row, e, m in zip(rows, expected, mass):
        key = (row["direction"], float(row["constant"]))
        out.setdefault(key, {})[(row["item"], row["category"])] = (float(e), float(m))
    return out


def summary_rows(config, items, rows):
    """Return the summary rows (see the module docstring)."""
    read_outs = item_read_outs(config, rows)
    typicality = {(it["item"], it["category"]): it["typicality"] for it in items}
    item_sets = {
        "all": [(it["item"], it["category"]) for it in items],
        "no_core": [
            (it["item"], it["category"]) for it in items if not it["is_ambiguous_core"]
        ],
    }
    out = []
    for (direction, constant), by_item in read_outs.items():
        base = read_outs[(direction, 0.0)]
        for item_set in ITEM_SETS:
            keys = item_sets[item_set]
            expected = np.array([by_item[k][0] for k in keys])
            change = expected - np.array([base[k][0] for k in keys])
            mass = np.array([by_item[k][1] for k in keys])
            rho = spearmanr(expected, [typicality[k] for k in keys]).statistic
            out.append(
                {
                    "direction": direction,
                    "constant": constant,
                    "items": item_set,
                    "n_items": len(keys),
                    "mean_expected_score": float(expected.mean()),
                    "mean_change": float(change.mean()),
                    "fraction_up": float((change > 0).mean()),
                    "mean_score_mass": float(mass.mean()),
                    "spearman_typicality": float(rho),
                }
            )
    return out


def run(config, config_path):
    run_id, run_dir, metadata = start_run(config, config_path)
    try:
        set_seed(config["seed"])
        lazy_model, vectors, cosines = prepare_directions(config, run_dir, metadata)
        items = read_grading_items(config)
        device, tokenizer, model = get_model(config, lazy_model, metadata)
        ids = score_token_ids(tokenizer, config["scores"])

        def check_prefix(tokenizer, context):
            check_score_context(tokenizer, context, ids)

        rows = sweep(
            config, model, tokenizer, items, vectors, device, ids, check_prefix
        )

        write_csv(items, run_dir / "items.csv")
        write_csv(rows, run_dir / "results.csv")
        write_csv(summary_rows(config, items, rows), run_dir / "summary.csv")
        html_path = run_dir / config["html_name"]
        write_html(config, items, rows, cosines, run_id, html_path)
        copy_page(config, html_path)
        metadata["status"] = "completed"
    except BaseException as error:
        metadata["status"] = "failed"
        metadata["error"] = "".join(traceback.format_exception(error))
        raise
    finally:
        metadata["finished_at"] = now_utc()
        write_metadata(metadata, run_dir / "metadata.json")
    return run_dir
