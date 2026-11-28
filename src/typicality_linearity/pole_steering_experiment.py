"""Pole steering experiment: how does steering along a typicality direction
change the log-probs of typical and atypical pole words?

Prompts: one prompt for each Rosch item, made from the template (see
steering_experiment.make_context), for example

    As an example of a fruit, the apple is fairly BLANK

The log-prob of each pole word at BLANK is read at the last token of the
context (log-softmax over the full vocabulary). All pole words are one token
and follow the same context, so one forward pass gives all of them.

Directions (see pole_steering.py), from the cached activations at
`position` (the period token) of the training prompts at `layer`, for each
activation type in `activation_types`:
- "category/<type>": the direction of the item's own category
- "general/<type>": the direction pooled over all categories and prompts
The items that `direction_ambiguity` removes are not used for the
directions. Controls: "random/<k>", random unit directions.

Steering: at layer L (hidden_states[L]) at the last token of the item,
h <- h + alpha x (norm of the unsteered h at that token) x unit direction.

Outputs go in `<output_dir>/<run_id>/`:
- config.yaml, metadata.json
- directions.npz: the unit directions
- direction_cosines.csv
- items.csv: one row per item, with its context, steered token and norm
- results.csv: one row per direction, steering constant and item, with the
  log-prob of each pole word
- <html_name>: the page (see pole_steering_plot.py). If `copy_html_to` is
  set, the page is also copied there.
"""

import csv
import shutil
import traceback
from pathlib import Path

import numpy as np
import yaml

from typicality_linearity.activation_source import LazyModel
from typicality_linearity.global_probe_experiment import (
    AMBIGUITY_COLUMNS,
    keep_mask,
    load_points,
)
from typicality_linearity.pole_steering import (
    CATEGORY,
    GENERAL,
    category_directions,
    direction_cosines,
    general_direction,
    pole_log_probs,
)
from typicality_linearity.pole_steering_plot import write_html
from typicality_linearity.run_metadata import (
    make_run_id,
    now_utc,
    set_seed,
    start_metadata,
    write_metadata,
)
from typicality_linearity.steering import (
    pole_token_ids,
    random_directions,
    register_steering,
    steer_mask,
)
from typicality_linearity.steering_experiment import (
    BLANK,
    check_context_is_prefix,
    encode_batch,
    read_items,
    write_csv,
)

REQUIRED_KEYS = (
    "experiment",
    "title",
    "model",
    "prompts_csv",
    "template",
    "positive_poles",
    "negative_poles",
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

RANDOM = "random"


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
    poles = list(config["positive_poles"]) + list(config["negative_poles"])
    # YAML reads true, no, on (and others) as booleans: quote them.
    not_text = [word for word in poles if not isinstance(word, str)]
    if not_text:
        raise ValueError(f"Pole words must be strings (quote them): {not_text}")
    if len(set(poles)) != len(poles):
        raise ValueError("A pole word is given more than once")


def direction_name(scope, activation_type):
    return f"{scope}/{activation_type}"


def compute_directions(config, lazy_model, metadata):
    """Return (directions, category_of_direction).

    directions: {name: unit direction}. For the category scope, the name is
    "category/<type>/<category>". category_of_direction: {name: category or
    None}.
    """
    point_rows, types_by_prompt = load_points(
        config, lazy_model, metadata, types=config["activation_types"]
    )
    layer_index = config["layers"].index(config["layer"])
    y = -np.array([float(row["rating_zscore"]) for row in point_rows])
    categories = [row["item_category"] for row in point_rows]
    keep = keep_mask(point_rows, config["direction_ambiguity"])
    metadata["n_direction_items"] = int(keep.sum())

    directions = {}
    category_of = {}
    for activation_type in config["activation_types"]:
        x_by_prompt = [
            types[activation_type][:, layer_index].astype(np.float64)
            for types in types_by_prompt.values()
        ]
        by_category = category_directions(
            x_by_prompt, y, categories, keep, config["n_groups"]
        )
        for category, direction in by_category.items():
            name = f"{direction_name(CATEGORY, activation_type)}/{category}"
            directions[name] = direction
            category_of[name] = category
        name = direction_name(GENERAL, activation_type)
        directions[name] = general_direction(
            x_by_prompt, y, categories, keep, config["n_groups"]
        )
        category_of[name] = None
    return directions, category_of


def steering_vectors(config, directions, d_model):
    """Return {name: function(item categories) -> array (batch, d)}.

    The names are "category/<type>", "general/<type>" and "random/<k>".
    """
    vectors = {}
    for activation_type in config["activation_types"]:
        prefix = direction_name(CATEGORY, activation_type)

        def by_category(categories, prefix=prefix):
            return np.stack([directions[f"{prefix}/{c}"] for c in categories])

        vectors[prefix] = by_category
        general = directions[direction_name(GENERAL, activation_type)]
        vectors[direction_name(GENERAL, activation_type)] = (
            lambda categories, v=general: np.tile(v, (len(categories), 1))
        )
    randoms = random_directions(config["n_random_directions"], d_model, config["seed"])
    for k, vector in enumerate(randoms):
        vectors[f"{RANDOM}/{k}"] = lambda categories, v=vector: np.tile(
            v, (len(categories), 1)
        )
    return vectors, randoms


def forward_log_probs(model, input_ids, attention_mask, pole_ids, layer=None):
    """Return (pole log-probs (batch, n_poles), hidden_states[layer] or None)."""
    import torch

    last = attention_mask.sum(dim=1) - 1
    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=layer is not None,
            logits_to_keep=last[:, None],
        )
    log_probs = pole_log_probs(output.logits[:, 0], pole_ids)
    hidden = None
    if layer is not None:
        hidden = output.hidden_states[layer].float()
    return log_probs, hidden


def sweep_batch(
    config, model, tokenizer, batch, vectors, ids, check_prefix, device, hook
):
    """Return (result rows, token info) for one batch of items.

    ids: {label: token id} of the tokens to read at the end of the context.
    The result column of a label is "logprob_<label>". check_prefix(tokenizer,
    context) raises an error if the tokens cannot be read at the end of the
    context.
    """
    import torch

    poles = list(ids)
    pole_ids = torch.tensor([ids[w] for w in poles], device=device)
    contexts = [item["context"] for item in batch]
    for context in contexts:
        check_prefix(tokenizer, context)
    input_ids, attention_mask, item_index = encode_batch(
        tokenizer,
        contexts,
        [item["item_text"] for item in batch],
        config["prefix_token"],
        device,
    )
    hook.vector = None
    base, hidden = forward_log_probs(
        model, input_ids, attention_mask, pole_ids, config["layer"]
    )
    mask = steer_mask(attention_mask.cpu(), "item", item_index).to(device)
    norms = hidden.norm(dim=-1)[torch.arange(len(batch)), item_index.to(device)]
    token_info = [
        {
            "item_token_index": int(index),
            "item_token": tokenizer.decode([int(input_ids[row, index])]),
            "steer_norm": float(norm),
        }
        for row, (index, norm) in enumerate(zip(item_index, norms.tolist()))
    ]

    hook.mask = mask
    categories = [item["category"] for item in batch]
    rows = []
    for name, make_vectors in vectors.items():
        unit_vectors = torch.tensor(
            make_vectors(categories), dtype=torch.float32, device=device
        )
        for constant in config["steering_constants"]:
            constant = float(constant)
            if constant == 0:
                log_probs = base
            else:
                hook.vector = constant * norms[:, None] * unit_vectors
                log_probs, _ = forward_log_probs(
                    model, input_ids, attention_mask, pole_ids
                )
                hook.vector = None
            for row, item in enumerate(batch):
                record = {
                    "direction": name,
                    "constant": constant,
                    "item": item["item"],
                    "category": item["category"],
                }
                for column, word in enumerate(poles):
                    record[f"logprob_{word}"] = float(log_probs[row, column])
                rows.append(record)
    return rows, token_info


def pole_ids_and_check(config, tokenizer):
    """Return ({pole word: token id}, prefix check) for the pole words."""
    poles = list(config["positive_poles"]) + list(config["negative_poles"])

    def check_prefix(tokenizer, context):
        check_context_is_prefix(tokenizer, context, poles)

    return pole_token_ids(tokenizer, poles), check_prefix


def sweep(config, model, tokenizer, items, vectors, device, ids, check_prefix):
    """Return the result rows. Adds the steered token and norm to each item.

    ids and check_prefix: see sweep_batch.
    """
    hook, handle = register_steering(model, config["layer"])
    rows = []
    batch_size = config["batch_size"]
    try:
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            print(f"Items {start + 1}-{start + len(batch)} of {len(items)}")
            batch_rows, token_info = sweep_batch(
                config,
                model,
                tokenizer,
                batch,
                vectors,
                ids,
                check_prefix,
                device,
                hook,
            )
            rows.extend(batch_rows)
            for item, info in zip(batch, token_info):
                item.update(info)
    finally:
        handle.remove()
    return rows


def write_cosines(cosines, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["direction_a", "direction_b", "cosine"])
        writer.writerows(cosines)


def prepare_directions(config, run_dir, metadata):
    """Compute the directions and the steering vectors, and save the
    directions and their cosines in run_dir.

    Return (lazy model, steering vectors, cosines).
    """
    lazy_model = LazyModel(config, metadata)
    directions, _ = compute_directions(config, lazy_model, metadata)
    d_model = len(next(iter(directions.values())))
    vectors, randoms = steering_vectors(config, directions, d_model)
    saved = dict(directions)
    for k, vector in enumerate(randoms):
        saved[f"{RANDOM}/{k}"] = vector
    np.savez(
        run_dir / "directions.npz",
        **{name: v.astype(np.float32) for name, v in saved.items()},
    )
    cosines = direction_cosines(directions)
    write_cosines(cosines, run_dir / "direction_cosines.csv")
    return lazy_model, vectors, cosines


def get_model(config, lazy_model, metadata):
    """Return (device, tokenizer, model). Use the model of lazy_model if it
    was loaded for the activation extraction."""
    from typicality_linearity.activations import choose_device, load_model

    if lazy_model.model is None:
        device = choose_device(config["device"])
        tokenizer, model = load_model(config["model"], device, config["dtype"])
    else:
        device = lazy_model.device
        tokenizer, model = lazy_model.tokenizer, lazy_model.model
    metadata["device"] = device
    return device, tokenizer, model


def start_run(config, config_path):
    """Make the run directory, save the config. Return (run id, run dir, metadata)."""
    run_id = make_run_id(config["experiment"])
    run_dir = Path(config["output_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    metadata = start_metadata(run_id, config, config_path, run_dir)
    metadata["activation_sources"] = {}
    write_metadata(metadata, run_dir / "metadata.json")
    return run_id, run_dir, metadata


def copy_page(config, html_path):
    if config["copy_html_to"]:
        shutil.copy(html_path, Path(config["copy_html_to"]) / config["html_name"])


def run(config, config_path):
    run_id, run_dir, metadata = start_run(config, config_path)
    try:
        set_seed(config["seed"])
        lazy_model, vectors, cosines = prepare_directions(config, run_dir, metadata)
        items = read_items(config)
        device, tokenizer, model = get_model(config, lazy_model, metadata)
        ids, check_prefix = pole_ids_and_check(config, tokenizer)
        rows = sweep(
            config, model, tokenizer, items, vectors, device, ids, check_prefix
        )

        write_csv(items, run_dir / "items.csv")
        write_csv(rows, run_dir / "results.csv")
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
