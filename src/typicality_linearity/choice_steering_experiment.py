"""Steering of the few-shot typicality choice at one layer.

The choice task is the one of choice_typicality_experiment.py (three solved
examples, then a choice between the target and an anchor; three anchors,
both orders, the nonce category), with the prompt format of the config.

Two steps:

1. make_directions (no model, the activation cache only): for each category,
   the unit difference-of-means probe at the steering layer, trained on all
   items of the category, on the mean raw activation of each item over the
   training prompt formats (see choice_steering.py). Also one random unit
   direction (control). Written to `directions.path` (npz and json).

2. run (loads the model): for each trial, the log probabilities of the target
   and the anchor at each setting. A setting is a direction and an alpha:
   "probe" (the probe of the test category, also in the nonce trials) at each
   alpha, and each random direction at each alpha that is not 0 (at alpha 0
   it is the same as the probe). The vector is added at the last context
   token only (see choice_steering.py).

Optional keys: `steer_position` ("last_context", the default: the last
context token; "target_last": the last token of the target item in the last
choice of the context, also in the nonce trials; "target_all": all tokens
of the target item in the last choice of the context, each with its own
||h||), `probe_source`
("period", the default: the probes of directions.path; "item_token_loo":
for each target item, a probe fitted at the steered token, leave one out,
see item_token_probes; needs steer_position target_last; "period_loo": for
each target item, the period probe of its category fitted without the
item, see period_loo_probes; make_directions writes them to directions.path),
`row_batch_size` (the most rows of one context in one forward pass; default
all), `allow_tf32` (default false), `html_name` and
`copy_html_to`.

Random directions: `n_random_directions` (default 1) unit directions from a
standard normal vector, with the seeds directions.random_seed + k. With one,
it is called "random"; with more, random_00, random_01, ... (random_00 is the
same direction as "random"). With 0, only the probe is steered (no
items.csv rows, figure line or page for a random direction). With 2 or more, the random directions give the
null region of each metric at each alpha (significance.csv).

For each setting:

    real = mean over the anchors and both orders of
           log p(target) - log p(anchor)
    nonce = the same with the nonce category, steered in the same way
    score = real - nonce

Evaluation, for each setting, ambiguity, score kind and metric, in each
category and the mean over the categories:
- spearman, pearson: with the Rosch typicality (target_sign x target)
- slope: the least squares slope of the score on the typicality (nats per
  unit of typicality)
- mean: the mean score over the items

Outputs go in `<output_dir>/<run_id>/`:
- config.yaml, metadata.json, directions.npz, directions.json
- trials.csv: one row per trial (condition, items, anchor level, order,
  numbers of tokens, context)
- log_probs.npz: log_p (n_trials, n_settings, 2: target, anchor), n_tokens,
  and the direction and alpha of each setting
- item_scores.npz: real, nonce and score (n_settings, n_items), for each
  setting (direction, alpha), with alpha 0 also for each random direction
- items.csv: one row per item and setting of the probe and the first random
  direction, with real, nonce and score
- summary.csv: one row per setting, ambiguity, score kind and metric, with
  the mean over the categories and the value in each category
- significance.csv (2 or more random directions): one row per ambiguity,
  score kind, metric, scope (a category or "mean") and alpha, with the probe
  value, the baseline (alpha 0), quantiles of the random directions, and p
  and p_alphas (see null_values)
- one_sided.csv (2 or more random directions): one-sided tests of the mean
  score (the prediction: it rises with alpha), see one_sided_rows
- random_directions.npz (1 or more random directions): name, seed and
  vector of each random direction
- <png_name>: the mean over the categories of the score against alpha (see
  choice_steering_plot.py)
- <html_name> (optional key): the page with the effect in each category (see
  choice_steering_page.py). If `copy_html_to` is set, the page is also
  copied there.
"""

import csv
import json
import shutil
import traceback
import warnings
from pathlib import Path

import numpy as np
import yaml

from typicality_linearity.choice_steering import (
    category_directions,
    first_token_index,
    loo_probe_directions,
    probe_direction,
    random_direction,
    steer_token_index,
    steered_log_probs,
)
from typicality_linearity.choice_typicality import (
    ANCHOR_LEVELS,
    ORDERS,
    PROMPT_FORMATS,
    make_trials,
    pick_anchors,
)
from typicality_linearity.global_pca_experiment import read_rows
from typicality_linearity.global_probe_experiment import (
    AMBIGUITY_COLUMNS,
    keep_mask,
    metric_value,
)
from typicality_linearity.probes import extreme_groups
from typicality_linearity.run_metadata import (
    make_run_id,
    now_utc,
    set_seed,
    start_metadata,
    write_metadata,
)

REQUIRED_KEYS = (
    "experiment",
    "title",
    "model",
    "rosch_csv",
    "prompt_format",
    "examples",
    "swap_examples",
    "nonce_category",
    "layer",
    "alphas",
    "directions",
    "ambiguity",
    "metrics",
    "target",
    "target_sign",
    "device",
    "dtype",
    "prefix_token",
    "seed",
    "output_dir",
    "png_name",
    "copy_png_to",
)
DIRECTION_KEYS = (
    "path",
    "prompts_csv",
    "prompt_columns",
    "layers",
    "position",
    "n_groups",
    "batch_size",
    "activation_cache_dir",
    "random_seed",
)
METRIC_NAMES = ("spearman", "pearson", "slope", "mean")
LAST_CONTEXT = "last_context"
TARGET_LAST = "target_last"
TARGET_ALL = "target_all"
STEER_POSITIONS = (LAST_CONTEXT, TARGET_LAST, TARGET_ALL)
PERIOD = "period"
ITEM_TOKEN_LOO = "item_token_loo"
PERIOD_LOO = "period_loo"
PROBE_SOURCES = (PERIOD, ITEM_TOKEN_LOO, PERIOD_LOO)
STEER_TEXT = {
    LAST_CONTEXT: "the last context token",
    TARGET_LAST: "the last token of the target item",
    TARGET_ALL: "all tokens of the target item",
}
SCORE_KINDS = ("score", "real", "nonce")
PROBE = "probe"
RANDOM = "random"

# One row per trial. The log probabilities of all settings are in
# log_probs.npz, in the order of the trials.
TRIAL_COLUMNS = (
    "trial",
    "condition",
    "category",
    "target",
    "anchor",
    "anchor_level",
    "order",
    "n_tokens_target",
    "n_tokens_anchor",
    "context",
)


def load_config(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"Config {path} is missing keys: {missing}")
    missing = [key for key in DIRECTION_KEYS if key not in config["directions"]]
    if missing:
        raise ValueError(f"Config {path} directions is missing keys: {missing}")
    if config["prompt_format"] not in PROMPT_FORMATS:
        raise ValueError(f"Unknown prompt format {config['prompt_format']!r}")
    for setting in config["ambiguity"]:
        if setting not in AMBIGUITY_COLUMNS:
            raise ValueError(f"Unknown ambiguity {setting!r}")
    for metric in config["metrics"]:
        if metric not in METRIC_NAMES:
            raise ValueError(f"Unknown metric {metric!r}; use one of {METRIC_NAMES}")
    if steer_position(config) not in STEER_POSITIONS:
        raise ValueError(
            f"Unknown steer_position {steer_position(config)!r}; "
            f"use one of {STEER_POSITIONS}"
        )
    if probe_source(config) not in PROBE_SOURCES:
        raise ValueError(
            f"Unknown probe_source {probe_source(config)!r}; use one of {PROBE_SOURCES}"
        )
    if probe_source(config) == ITEM_TOKEN_LOO and steer_position(config) != TARGET_LAST:
        raise ValueError("probe_source item_token_loo needs steer_position target_last")
    if 0 not in config["alphas"]:
        raise ValueError("alphas must contain 0 (the unsteered baseline)")
    if config["layer"] not in config["directions"]["layers"]:
        raise ValueError("The steering layer must be in directions.layers")
    return config


def steer_position(config):
    return config.get("steer_position", LAST_CONTEXT)


def probe_source(config):
    return config.get("probe_source", PERIOD)


def typicality_of(config, rows):
    return np.array([config["target_sign"] * float(r[config["target"]]) for r in rows])


# Step 1: directions


def extraction_config(config):
    """The config for get_activations: the cache key of the activations."""
    directions = config["directions"]
    return {
        "experiment": config["experiment"],
        "model": config["model"],
        "dtype": config["dtype"],
        "device": config["device"],
        "prefix_token": config["prefix_token"],
        "layers": directions["layers"],
        "positions": [directions["position"]],
        "batch_size": directions["batch_size"],
        "activation_cache_dir": directions["activation_cache_dir"],
    }


def mean_training_activation(config, metadata):
    """Return x̄ (n_rows, d_model): the mean raw activation of each row of
    directions.prompts_csv over the training prompt formats, at the steering
    layer. From the activation cache only."""
    from typicality_linearity.activation_source import get_activations
    from typicality_linearity.raw_pca_experiment import CacheOnly

    directions = config["directions"]
    extraction = extraction_config(config)
    model = CacheOnly(extraction, metadata)
    rows = read_rows(directions["prompts_csv"])
    layer_index = directions["layers"].index(config["layer"])
    total = None
    metadata["activation_sources"] = {}
    for number, prompt in enumerate(directions["prompt_columns"], 1):
        extracted, source = get_activations(
            extraction,
            model,
            prompt,
            [row[prompt] for row in rows],
            [row["item_text"] for row in rows],
        )
        metadata["activation_sources"][prompt] = source
        values = np.asarray(
            extracted.activations[directions["position"]][:, layer_index],
            dtype=np.float64,
        )
        total = values if total is None else total + values
        del extracted
        print(f"[{number}/{len(directions['prompt_columns'])}] {prompt}", flush=True)
    return rows, total / len(directions["prompt_columns"])


def direction_summary(categories, vectors, norms, random):
    """Return the facts of the directions for directions.json."""
    cosine = vectors @ vectors.T
    return {
        "categories": list(categories),
        "difference_norm": {c: float(n) for c, n in zip(categories, norms)},
        "cosine_between_categories": {
            a: {b: float(cosine[i, j]) for j, b in enumerate(categories)}
            for i, a in enumerate(categories)
        },
        "cosine_with_random": {
            c: float(v @ random) for c, v in zip(categories, vectors)
        },
    }


def make_directions(config, config_path, activations=mean_training_activation):
    """Write directions.npz and directions.json to directions.path. Return
    the path of the npz. activations(config, metadata) returns (rows, x̄)."""
    directions = config["directions"]
    metadata = {"config_path": str(config_path), "created_at": now_utc()}
    rows, x = activations(config, metadata)
    categories = [r["category"] for r in rows]
    found = category_directions(
        x, categories, typicality_of(config, rows), directions["n_groups"]
    )
    names = list(found)
    vectors = np.stack([found[c][0] for c in names])
    norms = np.array([found[c][1] for c in names])
    random = random_direction(x.shape[1], directions["random_seed"])
    arrays = {
        "categories": np.array(names),
        "probe": vectors,
        "random": random,
        "layer": np.array(config["layer"]),
    }
    loo_summary = None
    if probe_source(config) == PERIOD_LOO:
        arrays.update(loo_arrays(config, rows, x))
        loo_summary = loo_check(arrays, names)

    path = Path(directions["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    summary = direction_summary(names, vectors, norms, random)
    if loo_summary is not None:
        summary["item_probe_cosine_with_category_probe"] = loo_summary
    summary.update(
        {
            "layer": config["layer"],
            "model": config["model"],
            "position": directions["position"],
            "prompt_columns": directions["prompt_columns"],
            "n_groups": directions["n_groups"],
            "n_items": len(rows),
            "random_seed": directions["random_seed"],
            **metadata,
        }
    )
    with open(path.with_suffix(".json"), "w") as f:
        json.dump(summary, f, indent=2)
    return path


def loo_arrays(config, rows, x):
    """The leave-one-out period probes: for each row, the probe of its
    category fitted on the other items (loo_probe_directions)."""
    categories = np.array([r["category"] for r in rows])
    item_probe = loo_probe_directions(
        x, categories, typicality_of(config, rows), config["directions"]["n_groups"]
    )
    return {
        "item_probe": item_probe,
        "item_category": categories,
        "item_text": np.array([r["item_text"] for r in rows]),
    }


def loo_check(arrays, names):
    """Return {category: {mean, min}}: the cosine of the leave-one-out
    probes of a category with the probe of all its items."""
    result = {}
    for k, c in enumerate(names):
        inside = arrays["item_category"] == c
        cosine = arrays["item_probe"][inside] @ arrays["probe"][k]
        result[c] = {"mean": float(cosine.mean()), "min": float(cosine.min())}
    return result


def load_directions(config):
    """Return {category: unit probe} from directions.path."""
    path = Path(config["directions"]["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Make it first with "
            "scripts/make_choice_steering_directions.py"
        )
    data = np.load(path)
    if int(data["layer"]) != config["layer"]:
        raise ValueError(f"{path} is for layer {int(data['layer'])}")
    return {str(c): v for c, v in zip(data["categories"], data["probe"])}


def n_random_directions(config):
    return int(config.get("n_random_directions", 1))


def random_names(config):
    """The names of the random directions: "random" if there is one (the
    first runs), else random_00, random_01, ..."""
    n = n_random_directions(config)
    if n < 0:
        raise ValueError("n_random_directions must be 0 or more")
    if n == 0:
        return []
    if n == 1:
        return [RANDOM]
    return [f"{RANDOM}_{k:02d}" for k in range(n)]


def random_matrix(config, d_model):
    """The random unit directions (n_random, d_model). Direction k has the
    seed directions.random_seed + k, so direction 0 is the same as in a run
    with one random direction."""
    seed = config["directions"]["random_seed"]
    if n_random_directions(config) == 0:
        return np.zeros((0, d_model))
    return np.stack(
        [
            random_direction(d_model, seed + k)
            for k in range(n_random_directions(config))
        ]
    )


def save_random_directions(config, randoms, path):
    """Write the random unit directions of the run to path (npz): name,
    seed and vector (n_random, d_model). d_model is the size of the probes
    in directions.path."""
    d_model = np.load(config["directions"]["path"])["probe"].shape[1]
    seed = config["directions"]["random_seed"]
    np.savez_compressed(
        path,
        name=np.array(randoms),
        seed=np.array([seed + k for k in range(len(randoms))]),
        vector=random_matrix(config, d_model).astype(np.float32),
    )


def is_random(direction):
    return direction.startswith(RANDOM)


# Step 2: steering


def make_settings(alphas, randoms=(RANDOM,)):
    """Return [(direction name, alpha)]: the probe at each alpha, then each
    random direction at each alpha that is not 0 (at alpha 0 all directions
    are the same)."""
    settings = [(PROBE, float(a)) for a in alphas]
    for name in randoms:
        settings += [(name, float(a)) for a in alphas if a != 0]
    return settings


def score_trials(config, trials, settings, metadata):
    """Return (log p (n_trials, n_settings, 2), n tokens (n_trials, 2)).
    The last axis is (target, anchor)."""
    from typicality_linearity.activations import (
        choose_device,
        load_model,
        prefix_token_id,
    )

    probes = load_directions(config)
    categories = list(probes)
    d_model = len(probes[categories[0]])
    randoms = random_names(config)
    device = choose_device(config["device"])
    metadata["device"] = device
    if config.get("allow_tf32", False):
        import torch

        # TF32 matrix products on NVIDIA GPUs: faster, about 3 significant
        # digits. The same for all settings of the run.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    metadata["allow_tf32"] = bool(config.get("allow_tf32", False))
    tokenizer, model = load_model(config["model"], device, config["dtype"])
    steer_indices = None
    if steer_position(config) in (TARGET_LAST, TARGET_ALL):
        steer_indices = [
            steer_token_index(tokenizer, t["context"], t["target_end"]) for t in trials
        ]
    first_indices = None
    if steer_position(config) == TARGET_ALL:
        first_indices = [
            target_first_index(tokenizer, t, last)
            for t, last in zip(trials, steer_indices)
        ]
    # Rows of directions: the probes, then the random directions. With the
    # period probes, one row per category; with item_token_loo and
    # period_loo, one row per
    # item (the trial's target_index).
    if probe_source(config) == ITEM_TOKEN_LOO:
        probe_matrix = item_token_probes(
            config, trials, steer_indices, model, tokenizer, device, probes, metadata
        )
    elif probe_source(config) == PERIOD_LOO:
        probe_matrix = period_loo_probes(config, trials)
    else:
        probe_matrix = np.stack([probes[c] for c in categories])
    directions = np.vstack([probe_matrix, random_matrix(config, d_model)])
    random_index = {name: len(probe_matrix) + k for k, name in enumerate(randoms)}
    jobs = []
    steered_tokens = {}
    for k, trial in enumerate(trials):
        if probe_source(config) in (ITEM_TOKEN_LOO, PERIOD_LOO):
            probe_index = trial["target_index"]
        else:
            probe_index = categories.index(trial["category"])
        job_settings = []
        for name, alpha in settings:
            index = probe_index if name == PROBE else random_index[name]
            job_settings.append((index, alpha))
        job = {
            "context": trial["context"],
            "continuations": [" " + trial["target"], " " + trial["anchor"]],
            "settings": job_settings,
        }
        if steer_position(config) == TARGET_LAST:
            job["steer_index"] = steer_indices[k]
            # One example per category, condition and order.
            key = f"{trial['category']} {trial['condition']} {trial['order']}"
            if key not in steered_tokens:
                ids = tokenizer.encode(trial["context"], add_special_tokens=False)
                steered_tokens[key] = tokenizer.decode(
                    ids[job["steer_index"] - 2 : job["steer_index"] + 1]
                )
        if steer_position(config) == TARGET_ALL:
            job["steer_index"] = first_indices[k]
            job["n_steered"] = steer_indices[k] - first_indices[k] + 1
            key = f"{trial['category']} {trial['condition']} {trial['order']}"
            if key not in steered_tokens:
                ids = tokenizer.encode(trial["context"], add_special_tokens=False)
                steered_tokens[key] = [
                    tokenizer.decode([i])
                    for i in ids[first_indices[k] : steer_indices[k] + 1]
                ]
        jobs.append(job)
    if steer_position(config) == TARGET_ALL:
        counts = np.array([job["n_steered"] for job in jobs])
        metadata["n_steered_tokens"] = {
            str(n): int((counts == n).sum()) for n in np.unique(counts)
        }
    metadata["steer_position"] = steer_position(config)
    metadata["steered_token_examples"] = steered_tokens
    return steered_log_probs(
        model,
        tokenizer,
        jobs,
        directions,
        config["layer"],
        device,
        prefix_token_id(tokenizer, config["prefix_token"]),
        row_batch_size=config.get("row_batch_size"),
    )


def target_first_index(tokenizer, trial, last_index):
    """The index of the first token of the target item in the last choice
    of the context (the token that holds its first character). last_index:
    the index of its last token."""
    start = trial["target_end"] - len(trial["target"])
    if trial["context"][start : trial["target_end"]] != trial["target"]:
        raise ValueError(f"The target {trial['target']!r} is not at target_end")
    first = first_token_index(tokenizer, trial["context"], start)
    if first > last_index:
        raise ValueError(f"No tokens of the target {trial['target']!r}")
    return first


def trial_rows(config, trials):
    """The rows of rosch_csv that target_index of the trials refers to: the
    rows of the categories of the trials."""
    used = {t["category"] for t in trials}
    rows = [r for r in read_rows(config["rosch_csv"]) if r["category"] in used]
    for t in trials:
        if rows[t["target_index"]]["item_text"] != t["target"]:
            raise ValueError("target_index does not match the rows of rosch_csv")
    return rows


def period_loo_probes(config, trials):
    """Return (n_items, d) unit probes, one per row of trial_rows: the
    leave-one-out period probe of the item (item_probe of directions.path,
    found by category and item text)."""
    path = Path(config["directions"]["path"])
    data = np.load(path)
    if "item_probe" not in data:
        raise ValueError(
            f"{path} has no leave-one-out probes. Make it with probe_source "
            "period_loo (scripts/make_choice_steering_directions.py)"
        )
    index = {
        (str(c), str(t)): k
        for k, (c, t) in enumerate(zip(data["item_category"], data["item_text"]))
    }
    rows = trial_rows(config, trials)
    missing = [
        r["item_text"] for r in rows if (r["category"], r["item_text"]) not in index
    ]
    if missing:
        raise ValueError(f"{path} has no leave-one-out probe for {missing}")
    keys = [index[(r["category"], r["item_text"])] for r in rows]
    return np.asarray(data["item_probe"], dtype=np.float64)[keys]


def item_token_probes(
    config, trials, steer_indices, model, tokenizer, device, period_probes, metadata
):
    """Return (n_items, d) unit probes fitted at the steered token.

    For each item (the rows of rosch_csv that the trials use), the activation
    at hidden_states[layer] of the steered token (the last token of the
    target) in its real trials, mean over the anchors and orders. The probe
    of item i is probe_direction of the other items of its category (leave
    one out), with directions.n_groups groups. Also adds to metadata the
    checks of each category, and "item_directions" (arrays; run saves them
    to item_directions.npz and takes them out of metadata).
    """
    from scipy.stats import spearmanr

    from typicality_linearity.activations import prefix_token_id
    from typicality_linearity.choice_steering import (
        loo_probe_directions,
        token_activations,
    )

    rows = trial_rows(config, trials)
    real = [k for k, t in enumerate(trials) if t["condition"] == "real"]
    acts = token_activations(
        model,
        tokenizer,
        [(trials[k]["context"], steer_indices[k]) for k in real],
        config["layer"],
        device,
        prefix_token_id(tokenizer, config["prefix_token"]),
        batch_size=config.get("activation_batch_size", 32),
    )
    x = np.zeros((len(rows), acts.shape[1]))
    counts = np.zeros(len(rows))
    for k, a in zip(real, acts):
        x[trials[k]["target_index"]] += a
        counts[trials[k]["target_index"]] += 1
    if (counts == 0).any():
        raise ValueError("An item has no real trial")
    x /= counts[:, None]
    categories = np.array([r["category"] for r in rows])
    typicality = typicality_of(config, rows)
    n_groups = config["directions"]["n_groups"]
    directions = loo_probe_directions(x, categories, typicality, n_groups)

    checks = {}
    for c in dict.fromkeys(categories.tolist()):
        inside = np.flatnonzero(categories == c)
        projection = np.einsum("ij,ij->i", x[inside], directions[inside])
        least, most = extreme_groups(typicality[inside], n_groups)
        # The typicality range along the probe of the category (all items),
        # as a fraction of the mean norm: the scale of alpha.
        full = probe_direction(x[inside], typicality[inside], n_groups)[0]
        span = (x[inside][most] @ full).mean() - (x[inside][least] @ full).mean()
        mean_direction = directions[inside].mean(axis=0)
        checks[c] = {
            "loo_spearman": float(spearmanr(projection, typicality[inside])[0]),
            "range_over_norm": float(span / np.linalg.norm(x[inside], axis=1).mean()),
            "mean_cosine_loo_to_mean": float(
                (
                    directions[inside]
                    @ (mean_direction / np.linalg.norm(mean_direction))
                ).mean()
            ),
            "cosine_with_period_probe": (
                float(full @ period_probes[c]) if c in period_probes else None
            ),
        }
    metadata["item_token_probe_checks"] = checks
    metadata["item_directions"] = {
        "directions": directions.astype(np.float32),
        "activations": x.astype(np.float32),
        "category": categories,
        "item_text": np.array([r["item_text"] for r in rows]),
        "typicality": typicality,
    }
    return directions


def one_sided_rows(item_scores, categories, kind="score"):
    """One-sided tests of the mean score against the random directions.

    The prediction: the mean score rises with alpha (sign(alpha) x change
    from alpha 0 is positive). item_scores: the arrays of item_scores.npz
    (direction, alpha, and kind: (n_settings, n_items)). categories: the
    category of each item. For each scope (each category and "mean", the
    mean over the categories):
    - p at each alpha that is not 0: (1 + the number of random directions
      with sign(alpha) x change >= that of the probe) / (1 + n random);
    - p_alphas: the same with the largest sign(alpha) x change over alpha
      (corrected over alpha);
    - antisymmetric at each |alpha|: (value(+alpha) - value(-alpha)) / 2
      and its one-sided p.
    Return a list of rows.
    """
    direction = np.asarray(item_scores["direction"])
    alpha = np.asarray(item_scores["alpha"], dtype=float)
    scores = np.asarray(item_scores[kind])
    categories = np.asarray(categories)
    names = ["probe"] + sorted(
        {str(d) for d in direction if str(d).startswith("random")}
    )
    alphas = sorted(a for a in set(alpha.tolist()) if a != 0)
    magnitudes = sorted({abs(a) for a in alphas if -a in alphas and a > 0})
    category_names = list(dict.fromkeys(categories.tolist()))

    def column(name, a):
        found = np.flatnonzero((direction == name) & (alpha == a))
        if len(found) == 0 and a == 0:
            found = np.flatnonzero((direction == "probe") & (alpha == 0))
        return scores[found[0]]

    def p_upper(observed, null):
        return (1 + int((null >= observed).sum())) / (1 + len(null))

    def value(name, a, scope):
        values = column(name, a)
        if scope == "mean":
            return np.mean([values[categories == c].mean() for c in category_names])
        return values[categories == scope].mean()

    rows = []
    for scope in ["mean"] + category_names:
        signed = {
            name: np.array(
                [
                    np.sign(a) * (value(name, a, scope) - value(name, 0.0, scope))
                    for a in alphas
                ]
            )
            for name in names
        }
        null = np.stack([signed[name] for name in names[1:]])
        row = {"scope": scope, "n_random": len(names) - 1}
        for k, a in enumerate(alphas):
            row[f"change_{a:+g}"] = float(signed["probe"][k] * np.sign(a))
            row[f"p_{a:+g}"] = p_upper(signed["probe"][k], null[:, k])
        row["p_alphas"] = p_upper(signed["probe"].max(), null.max(axis=1))
        for m in magnitudes:
            anti = {
                name: (value(name, m, scope) - value(name, -m, scope)) / 2
                for name in names
            }
            row[f"antisym_{m:g}"] = float(anti["probe"])
            row[f"p_antisym_{m:g}"] = p_upper(
                anti["probe"], np.array([anti[name] for name in names[1:]])
            )
        rows.append(row)
    return rows


def setting_score_arrays(trials, log_p, n_items):
    """Return {"real", "nonce", "score"}: arrays (n_settings, n_items), the
    same as item_scores for each setting (the mean over the anchor levels and
    orders; a self comparison counts as 0)."""
    n_comparisons = len(ANCHOR_LEVELS) * len(ORDERS)
    target_index = np.array([t["target_index"] for t in trials])
    difference = log_p[:, :, 0] - log_p[:, :, 1]
    result = {}
    for condition in ("real", "nonce"):
        inside = np.array([t["condition"] == condition for t in trials])
        sums = np.zeros((log_p.shape[1], n_items))
        np.add.at(sums.T, target_index[inside], difference[inside])
        result[condition] = sums / n_comparisons
    result["score"] = result["real"] - result["nonce"]
    return result


def setting_scores(trials, log_p, settings, n_items):
    """Return {(direction, alpha): {kind: array (n_items,)}}. At alpha 0,
    each random direction has the scores of the probe at alpha 0."""
    arrays = setting_score_arrays(trials, log_p, n_items)
    result = {}
    for s, setting in enumerate(settings):
        result[setting] = {kind: arrays[kind][s] for kind in SCORE_KINDS}
    zero = result[(PROBE, 0.0)]
    for name in dict.fromkeys(d for d, _ in settings if is_random(d)):
        result[(name, 0.0)] = zero
    return result


def slope(scores, typicality):
    """Least squares slope of scores on typicality."""
    t = typicality - typicality.mean()
    if len(t) < 2 or np.all(t == 0):
        return float("nan")
    return float(t @ (scores - scores.mean()) / (t @ t))


def metric_of(metric, scores, typicality):
    if metric == "slope":
        return slope(scores, typicality)
    if metric == "mean":
        return float(np.mean(scores))
    # n_groups is only used by the Wilcoxon AUC.
    return metric_value(metric, scores, typicality, 2)


def summary_rows(scores_by_setting, typicality, categories, keep_by_ambiguity, metrics):
    category_names = list(dict.fromkeys(categories.tolist()))
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for (direction, alpha), scores in sorted(scores_by_setting.items()):
            for ambiguity, keep in keep_by_ambiguity.items():
                for kind in SCORE_KINDS:
                    for metric in metrics:
                        values = {}
                        for category in category_names:
                            inside = keep & (categories == category)
                            values[category] = metric_of(
                                metric, scores[kind][inside], typicality[inside]
                            )
                        row = {
                            "direction": direction,
                            "alpha": alpha,
                            "ambiguity": ambiguity,
                            "score_kind": kind,
                            "metric": metric,
                            "n_items": int(keep.sum()),
                            "mean_over_categories": float(
                                np.nanmean(list(values.values()))
                            ),
                        }
                        row.update(values)
                        rows.append(row)
    return rows


# The null region of the random directions


NULL_QUANTILES = {"q025": 0.025, "q050": 0.05, "q500": 0.5, "q950": 0.95, "q975": 0.975}


def summary_table(summary, column):
    """Return {(ambiguity, kind, metric): {direction: {alpha: value}}}."""
    table = {}
    for row in summary:
        key = (row["ambiguity"], row["score_kind"], row["metric"])
        by_alpha = table.setdefault(key, {}).setdefault(row["direction"], {})
        by_alpha[float(row["alpha"])] = float(row[column])
    return table


def null_values(probe, randoms, alphas):
    """Return the null statistics of one scope.

    probe: {alpha: value}. randoms: list of {alpha: value}, one per random
    direction. At alpha 0 all are the same (the baseline b).

    Two-sided, on the change from b: p at alpha is (1 + the number of random
    directions with |r - b| >= |probe - b|) / (1 + n). p_alphas uses, for each
    random direction, its largest |r - b| over the alphas (corrected over the
    alphas).
    """
    base = probe[0.0]
    observed = np.array([probe[a] for a in alphas])
    null = np.array([[r[a] for a in alphas] for r in randoms])
    change = np.abs(observed - base)
    null_change = np.abs(null - base)
    largest = null_change.max(axis=1)
    n = len(randoms)
    result = []
    for k, alpha in enumerate(alphas):
        row = {"alpha": alpha, "observed": observed[k], "baseline": base}
        for name, q in NULL_QUANTILES.items():
            row[f"null_{name}"] = float(np.quantile(null[:, k], q))
        if alpha == 0:
            row["p"] = float("nan")
            row["p_alphas"] = float("nan")
        else:
            row["p"] = float((1 + np.sum(null_change[:, k] >= change[k])) / (1 + n))
            row["p_alphas"] = float((1 + np.sum(largest >= change[k])) / (1 + n))
        result.append(row)
    return result


def significance_rows(summary, alphas, categories):
    """One row per ambiguity, score kind, metric, scope (a category or
    "mean") and alpha: the probe value, the baseline, the quantiles of the
    random directions and p, p_alphas (see null_values)."""
    rows = []
    scopes = list(categories) + ["mean"]
    tables = {
        scope: summary_table(
            summary, "mean_over_categories" if scope == "mean" else scope
        )
        for scope in scopes
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for scope in scopes:
            for (ambiguity, kind, metric), by_direction in tables[scope].items():
                randoms = [v for d, v in by_direction.items() if is_random(d)]
                for row in null_values(by_direction[PROBE], randoms, alphas):
                    rows.append(
                        {
                            "ambiguity": ambiguity,
                            "score_kind": kind,
                            "metric": metric,
                            "scope": scope,
                            "n_random": len(randoms),
                            **row,
                        }
                    )
    return rows


def write_csv(rows, columns, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=columns, quoting=csv.QUOTE_ALL, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def run(config, config_path, scorer=score_trials, categories_subset=None):
    """scorer(config, trials, settings, metadata) returns (log p, n tokens)
    (tests pass a fake one). categories_subset: run only these categories
    (a short test run)."""
    from typicality_linearity.choice_steering_page import write_html
    from typicality_linearity.choice_steering_plot import save_alpha_figure

    run_id = make_run_id(config["experiment"])
    run_dir = Path(config["output_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    metadata = start_metadata(run_id, config, config_path, run_dir)
    metadata["device"] = None
    metadata["categories_subset"] = categories_subset
    write_metadata(metadata, run_dir / "metadata.json")

    try:
        set_seed(config["seed"])
        directions_path = Path(config["directions"]["path"])
        if directions_path.exists():
            shutil.copy(directions_path, run_dir / "directions.npz")
            if directions_path.with_suffix(".json").exists():
                shutil.copy(
                    directions_path.with_suffix(".json"), run_dir / "directions.json"
                )
        rows = read_rows(config["rosch_csv"])
        if categories_subset:
            unknown = set(categories_subset) - {r["category"] for r in rows}
            if unknown:
                raise ValueError(f"Unknown categories {sorted(unknown)}")
            rows = [r for r in rows if r["category"] in categories_subset]
        categories = np.array([r["category"] for r in rows])
        category_names = list(dict.fromkeys(categories.tolist()))
        metadata["anchors"] = {
            c: {level: row["item_text"] for level, row in pick_anchors(rows, c).items()}
            for c in category_names
        }
        trials = make_trials(
            rows,
            config["examples"],
            config["swap_examples"],
            config["nonce_category"],
            config["prompt_format"],
        )
        randoms = random_names(config)
        settings = make_settings(config["alphas"], randoms)
        metadata["n_trials"] = len(trials)
        metadata["n_settings"] = len(settings)
        metadata["random_directions"] = {
            name: config["directions"]["random_seed"] + k
            for k, name in enumerate(randoms)
        }
        metadata["example_prompts"] = {}
        for trial in trials:
            key = f"{trial['category']} {trial['condition']}"
            metadata["example_prompts"].setdefault(key, trial["context"])
        write_metadata(metadata, run_dir / "metadata.json")

        log_p, n_tokens = scorer(config, trials, settings, metadata)
        if "item_directions" in metadata:
            np.savez_compressed(
                run_dir / "item_directions.npz", **metadata.pop("item_directions")
            )

        # All log probabilities: one array. trials.csv has one row per trial.
        np.savez_compressed(
            run_dir / "log_probs.npz",
            log_p=log_p.astype(np.float32),
            n_tokens=n_tokens,
            direction=np.array([d for d, _ in settings]),
            alpha=np.array([a for _, a in settings]),
        )
        trial_rows = [
            dict(
                trial,
                trial=k,
                n_tokens_target=int(n_tokens[k, 0]),
                n_tokens_anchor=int(n_tokens[k, 1]),
            )
            for k, trial in enumerate(trials)
        ]
        write_csv(trial_rows, TRIAL_COLUMNS, run_dir / "trials.csv")

        scores_by_setting = setting_scores(trials, log_p, settings, len(rows))
        typicality = typicality_of(config, rows)
        np.savez_compressed(
            run_dir / "item_scores.npz",
            direction=np.array([d for d, _ in scores_by_setting]),
            alpha=np.array([a for _, a in scores_by_setting]),
            **{
                kind: np.stack([s[kind] for s in scores_by_setting.values()])
                for kind in SCORE_KINDS
            },
        )
        # items.csv: the probe and the first random direction only.
        item_rows = []
        for (direction, alpha), scores in sorted(scores_by_setting.items()):
            if direction != PROBE and direction not in randoms[:1]:
                continue
            for i, r in enumerate(rows):
                item_rows.append(
                    {
                        "direction": direction,
                        "alpha": alpha,
                        "item": r["item"],
                        "item_text": r["item_text"],
                        "category": r["category"],
                        "rating": r["rating"],
                        "typicality": typicality[i],
                        "is_ambiguous_core": r["is_ambiguous_core"],
                        "real": scores["real"][i],
                        "nonce": scores["nonce"][i],
                        "score": scores["score"][i],
                    }
                )
        write_csv(item_rows, list(item_rows[0]), run_dir / "items.csv")

        keep_by_ambiguity = {a: keep_mask(rows, a) for a in config["ambiguity"]}
        summary = summary_rows(
            scores_by_setting,
            typicality,
            categories,
            keep_by_ambiguity,
            list(config["metrics"]),
        )
        write_csv(summary, list(summary[0]), run_dir / "summary.csv")
        if randoms:
            save_random_directions(config, randoms, run_dir / "random_directions.npz")
        significance = None
        if len(randoms) > 1:
            alphas = sorted(float(a) for a in config["alphas"])
            significance = significance_rows(summary, alphas, category_names)
            write_csv(significance, list(significance[0]), run_dir / "significance.csv")
            one_sided = one_sided_rows(
                {
                    "direction": [d for d, _ in scores_by_setting],
                    "alpha": [a for _, a in scores_by_setting],
                    "score": np.stack([s["score"] for s in scores_by_setting.values()]),
                },
                categories,
            )
            write_csv(one_sided, list(one_sided[0]), run_dir / "one_sided.csv")

        png_path = save_alpha_figure(
            summary,
            run_dir / config["png_name"],
            ambiguity=config["ambiguity"][0],
            model_name=config["model"].split("/")[-1],
            layer=config["layer"],
            significance=significance,
            steer_text=STEER_TEXT[steer_position(config)],
        )
        if config["copy_png_to"] is not None:
            copy_dir = Path(config["copy_png_to"])
            copy_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(png_path, copy_dir / config["png_name"])
            metadata["png_copy"] = str(copy_dir / config["png_name"])
        # The page reads the files of the run folder, so the status must be
        # written first.
        metadata["status"] = "completed"
        write_metadata(metadata, run_dir / "metadata.json")
        # The page needs a random direction.
        if config.get("html_name") and randoms:
            html_path = write_html(run_dir, run_dir / config["html_name"])
            if config.get("copy_html_to") is not None:
                copy_dir = Path(config["copy_html_to"])
                copy_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy(html_path, copy_dir / config["html_name"])
                metadata["html_copy"] = str(copy_dir / config["html_name"])
    except BaseException:
        metadata["status"] = "failed"
        metadata["error"] = traceback.format_exc()
        metadata["finished_at"] = now_utc()
        write_metadata(metadata, run_dir / "metadata.json")
        raise

    metadata["status"] = "completed"
    metadata["finished_at"] = now_utc()
    write_metadata(metadata, run_dir / "metadata.json")
    return run_dir
