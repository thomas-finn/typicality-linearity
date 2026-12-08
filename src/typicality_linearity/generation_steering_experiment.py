"""Generation steering experiment: how do the generations of the model change
when we steer along the general typicality direction?

Directions: for each layer in `steering_layers`, one direction for each
kind in `direction_kinds`:
- "typicality": the general direction (see pole_steering.general_direction)
  on the raw cached activations at `position` (the period token) of the
  training prompts. The items that `direction_ambiguity` removes are not used.
- "random": a random unit direction (Gaussian, then normalised), a control.
  The random numbers come from (seed, layer).

For each initial prompt, steering layer, direction kind, steer mode (see
generation_steering.py) and nonzero alpha, the model samples `n_samples`
completions. alpha 0 (no steering) is sampled once for each prompt and is the
same for all layers and modes. All calls for one prompt use the same seed
(seed + prompt index), so sample k of each alpha uses the same random numbers.

Outputs go in `<output_dir>/<run_id>/`:
- config.yaml, metadata.json
- directions.npz: the unit direction of each kind and layer ("<kind>_layer_<L>")
- prompts.csv: one row per initial prompt, with its final token and the norm
  of the unsteered residual stream there at each steering layer
- generations.csv: one row per prompt, layer, direction, mode, alpha and
  sample. The alpha 0 rows have an empty layer, the direction "none" and the
  mode "none". If `stop_at_period`
  is true, a row stops at the first token that contains a period.
- <html_name>: the page (see generation_steering_plot.py). If `copy_html_to`
  is set, the page is also copied there.
"""

import time
import traceback

import numpy as np
import yaml

from typicality_linearity.activation_source import LazyModel
from typicality_linearity.generation_steering import (
    COMMAS,
    STEER_MODES,
    comma_token_ids,
    encode_prompt,
    period_token_ids,
    register_generation_steering,
    sample_completions,
)
from typicality_linearity.generation_steering_plot import write_html
from typicality_linearity.global_pca_experiment import extraction_config
from typicality_linearity.global_probe_experiment import (
    AMBIGUITY_COLUMNS,
    keep_mask,
    load_points,
)
from typicality_linearity.pole_steering import general_direction
from typicality_linearity.pole_steering_experiment import (
    copy_page,
    get_model,
    start_run,
)
from typicality_linearity.run_metadata import now_utc, set_seed, write_metadata
from typicality_linearity.steering_experiment import write_csv

REQUIRED_KEYS = (
    "experiment",
    "title",
    "model",
    "initial_prompts",
    "cat_contrast_csv",
    "prompt_columns",
    "layers",
    "position",
    "activation_cache_dir",
    "direction_ambiguity",
    "direction_kinds",
    "n_groups",
    "steering_layers",
    "steer_modes",
    "steering_constants",
    "n_samples",
    "temperature",
    "top_p",
    "max_new_tokens",
    "stop_at_period",
    "batch_size",
    "device",
    "dtype",
    "prefix_token",
    "seed",
    "output_dir",
    "html_name",
    "copy_html_to",
)

NO_MODE = "none"
PROMPT_KEYS = ("category", "priming", "prompt")
NO_DIRECTION = "none"
TYPICALITY = "typicality"
RANDOM = "random"
DIRECTION_KINDS = (TYPICALITY, RANDOM)


def load_config(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    check_config(config)
    return config


def check_config(config):
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"Missing config keys: {missing}")
    not_cached = [
        layer for layer in config["steering_layers"] if layer not in config["layers"]
    ]
    if not_cached:
        raise ValueError(f"steering_layers {not_cached} are not in layers")
    unknown = [mode for mode in config["steer_modes"] if mode not in STEER_MODES]
    if unknown:
        raise ValueError(f"Unknown steer modes {unknown}, use {STEER_MODES}")
    if config["direction_ambiguity"] not in AMBIGUITY_COLUMNS:
        raise ValueError(
            f"Unknown direction_ambiguity {config['direction_ambiguity']!r}"
        )
    kinds = config["direction_kinds"]
    unknown_kinds = [kind for kind in kinds if kind not in DIRECTION_KINDS]
    if unknown_kinds or not kinds or len(set(kinds)) != len(kinds):
        raise ValueError(
            f"direction_kinds must be different kinds of {DIRECTION_KINDS}"
        )
    constants = [float(c) for c in config["steering_constants"]]
    if 0.0 not in constants:
        raise ValueError("steering_constants must contain 0 (no steering)")
    if len(set(constants)) != len(constants):
        raise ValueError("A steering constant is given more than once")
    check_prompts(config["initial_prompts"])


def check_prompts(prompts):
    """Each initial prompt is a dict with category, priming and prompt. The
    prompts and the (category, priming) pairs must be different."""
    if not prompts:
        raise ValueError("initial_prompts must not be empty")
    for entry in prompts:
        missing = [key for key in PROMPT_KEYS if key not in entry]
        if missing:
            raise ValueError(f"An initial prompt has no {missing}: {entry}")
    texts = [entry["prompt"] for entry in prompts]
    if len(set(texts)) != len(texts):
        raise ValueError("Two initial prompts are the same")
    pairs = [(entry["category"], entry["priming"]) for entry in prompts]
    if len(set(pairs)) != len(pairs):
        raise ValueError("Two initial prompts have the same category and priming")


def random_direction(d, seed, layer):
    """Return a random unit direction (d,). The same (seed, layer) gives the
    same direction."""
    rng = np.random.default_rng([seed, layer])
    v = rng.standard_normal(d)
    return v / np.linalg.norm(v)


def compute_directions(config, lazy_model, metadata):
    """Return {(kind, layer): unit direction (d,)}."""
    typicality = typicality_directions(config, lazy_model, metadata)
    directions = {}
    for layer in config["steering_layers"]:
        for kind in config["direction_kinds"]:
            if kind == TYPICALITY:
                directions[(kind, layer)] = typicality[layer]
            else:
                d = len(typicality[layer])
                directions[(kind, layer)] = random_direction(d, config["seed"], layer)
    return directions


def typicality_directions(config, lazy_model, metadata):
    """Return {layer: unit general direction (d,)} on the raw activations."""
    point_rows, types_by_prompt = load_points(
        config, lazy_model, metadata, types=["raw"], with_items=False
    )
    y = -np.array([float(row["rating_zscore"]) for row in point_rows])
    categories = [row["item_category"] for row in point_rows]
    keep = keep_mask(point_rows, config["direction_ambiguity"])
    metadata["n_direction_items"] = int(keep.sum())

    directions = {}
    for layer in config["steering_layers"]:
        layer_index = config["layers"].index(layer)
        x_by_prompt = [
            types["raw"][:, layer_index].astype(np.float64)
            for types in types_by_prompt.values()
        ]
        directions[layer] = general_direction(
            x_by_prompt, y, categories, keep, config["n_groups"]
        )
    return directions


def prompt_info(config, model, tokenizer, prompt, prefix_id, device):
    """Return a dict with the final token of the prompt and the norm of the
    unsteered residual stream there at each steering layer."""
    import torch

    input_ids, attention_mask = encode_prompt(tokenizer, prompt, prefix_id, 1, device)
    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
    info = {
        "n_prompt_tokens": int(input_ids.shape[1]),
        "final_token": tokenizer.decode([int(input_ids[0, -1])]),
    }
    for layer in config["steering_layers"]:
        info[f"norm_layer_{layer}"] = float(output.hidden_states[layer][0, -1].norm())
    return info


def generation_rows(prompt_index, prompt, layer, kind, mode, alpha, seed, completions):
    rows = []
    for sample, completion in enumerate(completions):
        rows.append(
            {
                "prompt_index": prompt_index,
                "prompt": prompt,
                "layer": "" if layer is None else layer,
                "direction": kind,
                "mode": mode,
                "alpha": alpha,
                "sample": sample,
                "seed": seed,
                **completion,
            }
        )
    return rows


def n_generate_calls(config):
    """Return the number of generate calls of a run."""
    n_nonzero = sum(1 for c in config["steering_constants"] if float(c) != 0)
    n_steered = (
        len(config["steering_layers"])
        * len(config["direction_kinds"])
        * len(config["steer_modes"])
        * n_nonzero
    )
    return len(config["initial_prompts"]) * (1 + n_steered)


class Progress:
    """Print one line per generate call, with the elapsed time and an estimate
    of the time left. flush=True: the line shows also if stdout is a file."""

    def __init__(self, total):
        self.total = total
        self.done = 0
        self.start = time.monotonic()

    def step(self, label):
        self.done += 1
        elapsed = time.monotonic() - self.start
        left = elapsed / self.done * (self.total - self.done)
        print(
            f"[{self.done}/{self.total}] {label} "
            f"(elapsed {elapsed / 60:.1f} min, left about {left / 60:.1f} min)",
            flush=True,
        )


def sweep_prompt(
    config,
    model,
    tokenizer,
    prompt_index,
    directions,
    hooks,
    device,
    progress,
    stop_ids,
    comma_ids,
):
    """Return (prompt info, generation rows) for one initial prompt."""
    import torch

    from typicality_linearity.activations import prefix_token_id

    entry = config["initial_prompts"][prompt_index]
    prompt = entry["prompt"]
    prefix_id = prefix_token_id(tokenizer, config["prefix_token"])
    info = {
        "prompt_index": prompt_index,
        "category": entry["category"],
        "priming": entry["priming"],
        "prompt": prompt,
    }
    info.update(prompt_info(config, model, tokenizer, prompt, prefix_id, device))
    input_ids, attention_mask = encode_prompt(
        tokenizer, prompt, prefix_id, config["n_samples"], device
    )
    seed = config["seed"] + prompt_index
    sampling = {
        "temperature": config["temperature"],
        "top_p": config["top_p"],
        "max_new_tokens": config["max_new_tokens"],
    }

    completions = sample_completions(
        model, tokenizer, input_ids, attention_mask, sampling, seed, stop_ids
    )
    progress.step(f"Prompt {prompt_index + 1}, no steering")
    rows = generation_rows(
        prompt_index, prompt, None, NO_DIRECTION, NO_MODE, 0.0, seed, completions
    )
    for layer in config["steering_layers"]:
        hook = hooks[layer]
        for kind in config["direction_kinds"]:
            direction = torch.tensor(
                directions[(kind, layer)], dtype=torch.float32, device=device
            )
            for mode in config["steer_modes"]:
                for alpha in config["steering_constants"]:
                    alpha = float(alpha)
                    if alpha == 0:
                        continue
                    hook.start(direction, alpha, mode, comma_ids)
                    try:
                        completions = sample_completions(
                            model,
                            tokenizer,
                            input_ids,
                            attention_mask,
                            sampling,
                            seed,
                            stop_ids,
                        )
                    finally:
                        hook.stop()
                    progress.step(
                        f"Prompt {prompt_index + 1}, layer {layer}, {kind}, "
                        f"{mode}, alpha {alpha}"
                    )
                    rows.extend(
                        generation_rows(
                            prompt_index,
                            prompt,
                            layer,
                            kind,
                            mode,
                            alpha,
                            seed,
                            completions,
                        )
                    )
    return info, rows


def sweep(config, model, tokenizer, directions, device):
    """Return (prompt infos, generation rows) for all initial prompts."""
    stop_ids = period_token_ids(tokenizer) if config["stop_at_period"] else None
    comma_ids = comma_token_ids(tokenizer) if COMMAS in config["steer_modes"] else None
    hooks = {}
    handles = []
    try:
        for layer in config["steering_layers"]:
            hooks[layer], handle = register_generation_steering(model, layer)
            handles.append(handle)
        infos = []
        rows = []
        progress = Progress(n_generate_calls(config))
        for prompt_index in range(len(config["initial_prompts"])):
            info, prompt_rows = sweep_prompt(
                config,
                model,
                tokenizer,
                prompt_index,
                directions,
                hooks,
                device,
                progress,
                stop_ids,
                comma_ids,
            )
            infos.append(info)
            rows.extend(prompt_rows)
    finally:
        for handle in handles:
            handle.remove()
    return infos, rows


def run(config, config_path):
    run_id, run_dir, metadata = start_run(config, config_path)
    try:
        set_seed(config["seed"])
        lazy_model = LazyModel(extraction_config(config), metadata)
        directions = compute_directions(config, lazy_model, metadata)
        np.savez(
            run_dir / "directions.npz",
            **{
                f"{kind}_layer_{layer}": v.astype(np.float32)
                for (kind, layer), v in directions.items()
            },
        )
        device, tokenizer, model = get_model(config, lazy_model, metadata)
        infos, rows = sweep(config, model, tokenizer, directions, device)

        write_csv(infos, run_dir / "prompts.csv")
        write_csv(rows, run_dir / "generations.csv")
        html_path = run_dir / config["html_name"]
        write_html(config, infos, rows, run_id, html_path)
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
