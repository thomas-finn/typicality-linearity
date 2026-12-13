"""PCA of the raw activations only, for a layer sweep.

This is the raw part of global_pca_experiment.py. It reads the 565 rated
pairs from `prompts_csv` (data/processed/rosch/rosch_prompts.csv), one row per
pair, so it does not need the contrast files. For each layer, prompt format
and scope ("all" or one category) a PCA is fitted on a(i, c).

The model is never loaded. If an entry is not in the activation cache, the run
stops with an error.

Outputs go in `<output_dir>/<run_id>/`:
- config.yaml: copy of the config
- metadata.json: git commit, seed, environment, status
- variance_components.csv: one row per fit (see global_pca_experiment.py)
- <html_name>: the interactive page (see global_pca_plot.py)
If `copy_html_to` is set, the page is also copied to that directory.
"""

import csv
import shutil
import traceback
from pathlib import Path

import yaml

from typicality_linearity.activation_source import get_activations
from typicality_linearity.global_pca_experiment import (
    ACTIVATION_FORMULAS,
    ACTIVATION_LABELS,
    csv_rows_for_prompt,
    extraction_config,
    fit_prompt,
    scope_rows,
    write_csv,
)
from typicality_linearity.global_pca_plot import write_html
from typicality_linearity.rosch_prompts import PROMPT_FORMATS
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
    "prompts_csv",
    "prompt_columns",
    "layers",
    "position",
    "n_components",
    "variance_threshold",
    "batch_size",
    "device",
    "dtype",
    "prefix_token",
    "seed",
    "activation_cache_dir",
    "output_dir",
    "html_name",
    "copy_html_to",
)


class CacheOnly:
    """Stands in for LazyModel. A cache miss is an error, not a model run."""

    def __init__(self, config, metadata):
        self.config = config

    def extract(self, prompts, item_texts):
        raise RuntimeError(
            "An activation entry is not in the cache "
            f"({self.config['activation_cache_dir']}). This experiment does "
            "not load the model. Extract the activations first."
        )


def load_config(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"Config {path} is missing keys: {missing}")
    if not 0 < config["variance_threshold"] <= 1:
        raise ValueError("variance_threshold must be in (0, 1]")
    if config["n_components"] not in (2, 3):
        raise ValueError("n_components must be 2 or 3")
    return config


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def raw_activations(config, model, prompt, rows):
    """Return (array (n_rows, n_layers, d_model), source)."""
    extracted, source = get_activations(
        config,
        model,
        prompt,
        [row[prompt] for row in rows],
        [row["item_text"] for row in rows],
    )
    return extracted.activations[config["position"]], source


def run(config, config_path):
    run_id = make_run_id(config["experiment"])
    run_dir = Path(config["output_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    metadata = start_metadata(run_id, config, config_path, run_dir)
    write_metadata(metadata, run_dir / "metadata.json")

    try:
        set_seed(config["seed"])
        extraction = extraction_config(config)
        model = CacheOnly(extraction, metadata)
        metadata["activation_sources"] = {}

        rows = read_rows(config["prompts_csv"])
        categories = [row["category"] for row in rows]
        scopes = scope_rows(categories)

        all_fits = {}
        csv_rows = []
        prompts = config["prompt_columns"]
        for number, prompt in enumerate(prompts, 1):
            values, source = raw_activations(extraction, model, prompt, rows)
            metadata["activation_sources"][prompt] = source
            fits = fit_prompt(
                {"raw": values},
                config["layers"],
                scopes,
                config["n_components"],
                config["variance_threshold"],
            )
            del values
            all_fits[prompt] = fits
            csv_rows.extend(csv_rows_for_prompt(prompt, fits))
            print(f"[{number}/{len(prompts)}] {prompt}: {source}", flush=True)
            write_metadata(metadata, run_dir / "metadata.json")

        write_csv(csv_rows, run_dir / "variance_components.csv")

        points = {
            "item": [row["item"] for row in rows],
            "item_text": [row["item_text"] for row in rows],
            "category": categories,
            "rating_zscore": [float(row["rating_zscore"]) for row in rows],
        }
        html_path = write_html(
            run_dir / config["html_name"],
            title=config["title"],
            layers=config["layers"],
            prompts=prompts,
            prompt_formats={p: PROMPT_FORMATS.get(p, "") for p in prompts},
            activation_types=["raw"],
            activation_labels=ACTIVATION_LABELS,
            activation_formulas=ACTIVATION_FORMULAS,
            scopes=scopes,
            points=points,
            prompt_texts={p: [row[p] for row in rows] for p in prompts},
            fits=all_fits,
            variance_threshold=config["variance_threshold"],
        )
        if config["copy_html_to"] is not None:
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
