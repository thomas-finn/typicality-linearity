"""Score the Castro evaluation prompts with the Rosch global direction.

The direction is the one of page 3 of global_pooled_probe_experiment.py: one
difference-of-means direction trained on all Rosch items of all categories in
all training prompts (the mean over the prompts of the direction pooled over
categories, `over_categories_groups`). Here it is trained only on the raw
activations (the target rows of `cat_contrast_csv`).

The direction scores the raw activations of each Castro evaluation prompt
(`castro_prompt_columns` of `castro_eval_csv`). The score is x . direction,
also z-scored in each Castro category. The Castro items are never used for
training.

The Castro stats (`castro_stats`, {stat: sign}) take the place of the Rosch
ratings for evaluation. Typicality = sign x stat, so a higher value is more
typical: total_all and first_all have sign 1, rank_all has sign -1 (a low
mean output position is typical). Each metric is computed in each Castro
category, then averaged over the categories. A category where a stat is
constant (for example first_all 0 for all items) gives NaN, and the mean
ignores it.

Settings: ambiguity (of the Rosch training items), layer, n_groups.

Outputs go in `<output_dir>/<run_id>/`:
- config.yaml, metadata.json
- scores.npz and axes.json:
  - scores_raw, scores_z (ambiguity, layer, n_groups, castro prompt, item)
  - metrics_by_category (..., castro prompt, stat, metric, category)
  - metrics (..., castro prompt, stat, metric): the mean over the categories
- summary.csv: one row per setting, castro prompt, stat and metric
- <html_name>: the page (see castro_probe_plot.py). If `copy_html_to` is
  set, the page is also copied there.
"""

import csv
import json
import shutil
import traceback
import warnings
from pathlib import Path

import numpy as np
import yaml

from typicality_linearity.activation_source import LazyModel, get_activations
from typicality_linearity.castro_probe_plot import write_html
from typicality_linearity.castro_prompts import EVAL_PROMPT_FORMATS
from typicality_linearity.global_pca_experiment import extraction_config, read_rows
from typicality_linearity.global_pooled_probe_experiment import (
    GROUP_MODES,
    global_direction,
    zscore_within_categories,
)
from typicality_linearity.global_probe_experiment import (
    AMBIGUITY_COLUMNS,
    AMBIGUITY_LABELS,
    GROUP_LABELS,
    METRIC_LABELS,
    keep_mask,
    load_points,
    metric_value,
)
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
    "cat_contrast_csv",
    "prompt_columns",
    "castro_eval_csv",
    "castro_prompt_columns",
    "castro_stats",
    "layers",
    "position",
    "ambiguity",
    "n_groups",
    "over_categories_groups",
    "metrics",
    "target",
    "target_sign",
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

# Metrics that use only the order or the values of the stat. The Wilcoxon AUC
# needs extreme groups, which are not well defined with many ties (first_all).
METRIC_NAMES = ("spearman", "pearson")

STAT_LABELS = {
    "total_all": "total_all (proportion who listed the item)",
    "first_all": "first_all (proportion who listed the item first)",
    "rank_all": "rank_all (mean output position; lower is earlier)",
}

SUMMARY_COLUMNS = (
    "ambiguity",
    "layer",
    "n_groups",
    "castro_prompt",
    "stat",
    "metric",
    "n_rosch_items",
    "n_castro_items",
    "n_categories",
    "mean_over_categories",
)


def load_config(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"Config {path} is missing keys: {missing}")
    for setting in config["ambiguity"]:
        if setting not in AMBIGUITY_COLUMNS:
            raise ValueError(f"Unknown ambiguity {setting!r}")
    for metric in config["metrics"]:
        if metric not in METRIC_NAMES:
            raise ValueError(f"Unknown metric {metric!r}; use one of {METRIC_NAMES}")
    if config["over_categories_groups"] not in GROUP_MODES:
        raise ValueError(f"over_categories_groups must be one of {GROUP_MODES}")
    for stat, sign in config["castro_stats"].items():
        if sign not in (1, -1):
            raise ValueError(f"The sign of {stat} must be 1 or -1")
    return config


def castro_activations(config, lazy_model, metadata, castro_rows):
    """Return {prompt: raw activations (n_items, n_layers, d)}."""
    extraction = extraction_config(config)
    item_texts = [row["item_text"] for row in castro_rows]
    by_prompt = {}
    for prompt in config["castro_prompt_columns"]:
        extracted, source = get_activations(
            extraction,
            lazy_model,
            prompt,
            [row[prompt] for row in castro_rows],
            item_texts,
        )
        by_prompt[prompt] = extracted.activations[config["position"]].astype(np.float32)
        metadata["activation_sources"][prompt] = {"castro_eval_csv": source}
        print(f"Loaded {prompt}: {source}")
    return by_prompt


def castro_typicality(castro_rows, stats):
    """Return an array (n_stats, n_items): sign x stat."""
    return np.array(
        [[sign * float(row[stat]) for row in castro_rows] for stat, sign in stats]
    )


def metrics_in_categories(scores, typicality, categories, category_names, metrics):
    """Return an array (n_stats, n_metrics, n_categories).

    The metric between the scores and each typicality row, in each category.
    """
    result = np.full((len(typicality), len(metrics), len(category_names)), np.nan)
    for ci, category in enumerate(category_names):
        rows = categories == category
        for si, y in enumerate(typicality):
            for mi, metric in enumerate(metrics):
                # n_groups is only used by the Wilcoxon AUC.
                result[si, mi, ci] = metric_value(metric, scores[rows], y[rows], 2)
    return result


def write_summary(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)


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
        lazy_model = LazyModel(extraction_config(config), metadata)
        metadata["device"] = None
        metadata["activation_sources"] = {}
        rosch_rows, rosch_by_prompt = load_points(
            config, lazy_model, metadata, types=["raw"], with_items=False
        )
        castro_rows = read_rows(config["castro_eval_csv"])
        castro_by_prompt = castro_activations(config, lazy_model, metadata, castro_rows)

        prompts = list(config["prompt_columns"])
        castro_prompts = list(config["castro_prompt_columns"])
        layers = list(config["layers"])
        ambiguities = list(config["ambiguity"])
        group_counts = list(config["n_groups"])
        metrics = list(config["metrics"])
        stats = list(config["castro_stats"].items())
        stat_names = [stat for stat, _ in stats]

        rosch_categories = np.array([row["item_category"] for row in rosch_rows])
        rosch_target = np.array(
            [config["target_sign"] * float(row[config["target"]]) for row in rosch_rows]
        )
        castro_categories = np.array([row["item_category"] for row in castro_rows])
        category_names = list(dict.fromkeys(castro_categories.tolist()))
        typicality = castro_typicality(castro_rows, stats)

        shape = (len(ambiguities), len(layers), len(group_counts), len(castro_prompts))
        n_castro = len(castro_rows)
        arrays = {
            "scores_raw": np.empty(shape + (n_castro,)),
            "scores_z": np.empty(shape + (n_castro,)),
            "metrics_by_category": np.empty(
                shape + (len(stats), len(metrics), len(category_names))
            ),
        }
        n_rosch_items = {}
        for ai, ambiguity in enumerate(ambiguities):
            keep = keep_mask(rosch_rows, ambiguity)
            n_rosch_items[ambiguity] = int(keep.sum())
            for li in range(len(layers)):
                x_by_prompt = [rosch_by_prompt[p]["raw"][keep, li] for p in prompts]
                for gi, n_groups in enumerate(group_counts):
                    direction = global_direction(
                        x_by_prompt,
                        rosch_target[keep],
                        rosch_categories[keep],
                        n_groups,
                        config["over_categories_groups"],
                    )
                    for pi, prompt in enumerate(castro_prompts):
                        raw = castro_by_prompt[prompt][:, li] @ direction
                        index = (ai, li, gi, pi)
                        arrays["scores_raw"][index] = raw
                        arrays["scores_z"][index] = zscore_within_categories(
                            raw, castro_categories
                        )
                        arrays["metrics_by_category"][index] = metrics_in_categories(
                            raw, typicality, castro_categories, category_names, metrics
                        )
            print(f"Done {ambiguity} ({n_rosch_items[ambiguity]} Rosch items)")
        with warnings.catch_warnings():
            # A stat can be constant in all categories (NaN mean).
            warnings.simplefilter("ignore", RuntimeWarning)
            arrays["metrics"] = np.nanmean(arrays["metrics_by_category"], axis=-1)

        summary_rows = []
        for ai, ambiguity in enumerate(ambiguities):
            for li, layer in enumerate(layers):
                for gi, n_groups in enumerate(group_counts):
                    for pi, prompt in enumerate(castro_prompts):
                        for si, stat in enumerate(stat_names):
                            for mi, metric in enumerate(metrics):
                                index = (ai, li, gi, pi, si, mi)
                                by_category = arrays["metrics_by_category"][index]
                                summary_rows.append(
                                    {
                                        "ambiguity": ambiguity,
                                        "layer": layer,
                                        "n_groups": n_groups,
                                        "castro_prompt": prompt,
                                        "stat": stat,
                                        "metric": metric,
                                        "n_rosch_items": n_rosch_items[ambiguity],
                                        "n_castro_items": n_castro,
                                        "n_categories": int(
                                            np.isfinite(by_category).sum()
                                        ),
                                        "mean_over_categories": float(
                                            arrays["metrics"][index]
                                        ),
                                    }
                                )

        axes = {
            "ambiguity": ambiguities,
            "layer": layers,
            "n_groups": group_counts,
            "castro_prompt": castro_prompts,
            "stat": stat_names,
            "metric": metrics,
            "category": category_names,
        }
        np.savez_compressed(run_dir / "scores.npz", **arrays)
        with open(run_dir / "axes.json", "w") as f:
            json.dump(axes, f, indent=2)
        write_summary(summary_rows, run_dir / "summary.csv")
        metadata["n_rosch_items"] = n_rosch_items
        metadata["n_castro_items"] = n_castro

        points = {
            "item": [row["item"] for row in castro_rows],
            "category": castro_categories.tolist(),
        }
        for stat in stat_names:
            points[stat] = [float(row[stat]) for row in castro_rows]
        html_path = write_html(
            run_dir / config["html_name"],
            title=config["title"],
            axes=axes,
            arrays=arrays,
            points=points,
            prompt_texts={p: [row[p] for row in castro_rows] for p in castro_prompts},
            prompt_formats={p: EVAL_PROMPT_FORMATS.get(p, "") for p in castro_prompts},
            stat_signs=dict(stats),
            n_rosch_items=n_rosch_items,
            n_rosch_prompts=len(prompts),
            labels={
                "ambiguity": AMBIGUITY_LABELS,
                "n_groups": {str(k): v for k, v in GROUP_LABELS.items()},
                "metric": METRIC_LABELS,
                "stat": STAT_LABELS,
            },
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
