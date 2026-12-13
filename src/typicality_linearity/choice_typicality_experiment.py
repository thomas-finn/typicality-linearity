"""Few-shot typicality choice experiment (behavioural, no activations).

For each Rosch item (the target) and each of three anchors of its category
(the most typical, the median and the least typical item by rating, not
ambiguous core), the model sees three solved examples from other categories
and then "Of the TARGET and the ANCHOR, the better example of CATEGORY is
the". See choice_typicality.py for the prompt.

    real = mean over the anchors and both orders of
           log p(target) - log p(anchor)
    nonce = the same with the nonce word (for example "a wugawrar") as the
            category; the solved examples do not change
    score = real - nonce

The nonce score has the same items, lengths and positions, so the
subtraction removes the part of the preference that does not depend on the
category (item frequency, number of tokens, position). An anchor is not
compared with itself; that comparison counts as 0, so all items have
the same three anchors in the mean.

Evaluation: Spearman and Pearson between each score and the Rosch typicality
(target_sign x target; higher is more typical), in each category, then the
mean over the categories. Ambiguity settings remove items from the
evaluation; the anchors do not change.

Outputs go in `<output_dir>/<run_id>/`:
- config.yaml, metadata.json (with one example prompt per category)
- trials.csv: one row per trial (condition, target, anchor, anchor level,
  order, log p of both items and their numbers of tokens, context)
- items.csv: one row per Rosch item with real, nonce and score, and the
  real and nonce scores in each order
- summary.csv: one row per ambiguity, score kind and metric, with the mean
  over the categories and the value in each category
- <html_name>: the page (see choice_typicality_plot.py). If `copy_html_to`
  is set, the page is also copied there.
"""

import csv
import shutil
import traceback
import warnings
from pathlib import Path

import numpy as np
import yaml

from typicality_linearity.choice_typicality import (
    ANCHOR_LEVELS,
    ORDERS,
    continuation_log_probs,
    item_scores,
    make_trials,
    pick_anchors,
)
from typicality_linearity.choice_typicality_plot import write_html
from typicality_linearity.global_pca_experiment import read_rows
from typicality_linearity.global_probe_experiment import (
    AMBIGUITY_COLUMNS,
    AMBIGUITY_LABELS,
    METRIC_LABELS,
    keep_mask,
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
    "rosch_csv",
    "examples",
    "swap_examples",
    "nonce_category",
    "ambiguity",
    "metrics",
    "target",
    "target_sign",
    "batch_size",
    "device",
    "dtype",
    "prefix_token",
    "seed",
    "output_dir",
    "html_name",
    "copy_html_to",
)

METRIC_NAMES = ("spearman", "pearson")
SCORE_KINDS = ("score", "real", "nonce")
SCORE_LABELS = {
    "score": "Score (real − nonce)",
    "real": "Real category",
    "nonce": "Nonce category",
}

TRIAL_COLUMNS = (
    "condition",
    "category",
    "target",
    "anchor",
    "anchor_level",
    "order",
    "log_p_target",
    "log_p_anchor",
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
    for setting in config["ambiguity"]:
        if setting not in AMBIGUITY_COLUMNS:
            raise ValueError(f"Unknown ambiguity {setting!r}")
    for metric in config["metrics"]:
        if metric not in METRIC_NAMES:
            raise ValueError(f"Unknown metric {metric!r}; use one of {METRIC_NAMES}")
    return config


def score_trials(config, trials, metadata):
    """Add log_p_target, log_p_anchor and the token counts to each trial."""
    from typicality_linearity.activations import (
        choose_device,
        load_model,
        prefix_token_id,
    )

    device = choose_device(config["device"])
    metadata["device"] = device
    tokenizer, model = load_model(config["model"], device, config["dtype"])
    pairs = []
    for trial in trials:
        pairs.append((trial["context"], " " + trial["target"]))
        pairs.append((trial["context"], " " + trial["anchor"]))
    log_p, n_tokens = continuation_log_probs(
        model,
        tokenizer,
        pairs,
        config["batch_size"],
        device,
        prefix_token_id(tokenizer, config["prefix_token"]),
    )
    for k, trial in enumerate(trials):
        trial["log_p_target"] = float(log_p[2 * k])
        trial["log_p_anchor"] = float(log_p[2 * k + 1])
        trial["n_tokens_target"] = int(n_tokens[2 * k])
        trial["n_tokens_anchor"] = int(n_tokens[2 * k + 1])


def order_scores(trials, n_items):
    """Return {f"{condition}_{order}": array (n_items,)}: the mean over the
    anchor levels in one order (a self comparison counts as 0)."""
    result = {}
    for condition in ("real", "nonce"):
        for order in ORDERS:
            sums = np.zeros(n_items)
            for t in trials:
                if t["condition"] == condition and t["order"] == order:
                    sums[t["target_index"]] += t["log_p_target"] - t["log_p_anchor"]
            result[f"{condition}_{order}"] = sums / len(ANCHOR_LEVELS)
    return result


def category_metrics(scores, typicality, categories, keep, metrics):
    """Return {kind: {metric: {category: value}}} on the kept items."""
    category_names = list(dict.fromkeys(categories.tolist()))
    result = {}
    for kind in SCORE_KINDS:
        result[kind] = {}
        for metric in metrics:
            values = {}
            for category in category_names:
                rows = keep & (categories == category)
                # n_groups is only used by the Wilcoxon AUC.
                values[category] = metric_value(
                    metric, scores[kind][rows], typicality[rows], 2
                )
            result[kind][metric] = values
    return result


def write_csv(rows, columns, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=columns, quoting=csv.QUOTE_ALL, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def run(config, config_path, scorer=score_trials):
    """scorer(config, trials, metadata) adds the log probabilities (tests
    pass a fake one)."""
    run_id = make_run_id(config["experiment"])
    run_dir = Path(config["output_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    metadata = start_metadata(run_id, config, config_path, run_dir)
    metadata["device"] = None
    write_metadata(metadata, run_dir / "metadata.json")

    try:
        set_seed(config["seed"])
        rows = read_rows(config["rosch_csv"])
        categories = np.array([r["category"] for r in rows])
        category_names = list(dict.fromkeys(categories.tolist()))
        anchors = {c: pick_anchors(rows, c) for c in category_names}
        metadata["anchors"] = {
            c: {level: row["item_text"] for level, row in a.items()}
            for c, a in anchors.items()
        }
        trials = make_trials(
            rows,
            config["examples"],
            config["swap_examples"],
            config["nonce_category"],
        )
        metadata["n_trials"] = len(trials)
        metadata["example_prompts"] = {}
        for trial in trials:
            key = f"{trial['category']} {trial['condition']}"
            metadata["example_prompts"].setdefault(key, trial["context"])
        write_metadata(metadata, run_dir / "metadata.json")

        scorer(config, trials, metadata)
        write_csv(trials, TRIAL_COLUMNS, run_dir / "trials.csv")

        scores = item_scores(trials, len(rows))
        by_order = order_scores(trials, len(rows))
        typicality = np.array(
            [config["target_sign"] * float(r[config["target"]]) for r in rows]
        )
        item_rows = []
        for i, r in enumerate(rows):
            row = {
                "item": r["item"],
                "item_text": r["item_text"],
                "category": r["category"],
                "rating": r["rating"],
                "typicality": typicality[i],
                "is_ambiguous_core": r["is_ambiguous_core"],
                "is_ambiguous_extended": r["is_ambiguous_extended"],
                "n_anchors": int(scores["n_anchors"][i]),
                "real": scores["real"][i],
                "nonce": scores["nonce"][i],
                "score": scores["score"][i],
            }
            row.update({key: values[i] for key, values in by_order.items()})
            item_rows.append(row)
        write_csv(item_rows, list(item_rows[0]), run_dir / "items.csv")

        metrics = list(config["metrics"])
        results = {}
        summary_rows = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for ambiguity in config["ambiguity"]:
                keep = keep_mask(rows, ambiguity)
                results[ambiguity] = category_metrics(
                    scores, typicality, categories, keep, metrics
                )
                for kind in SCORE_KINDS:
                    for metric in metrics:
                        values = results[ambiguity][kind][metric]
                        row = {
                            "ambiguity": ambiguity,
                            "score_kind": kind,
                            "metric": metric,
                            "n_items": int(keep.sum()),
                            "mean_over_categories": float(
                                np.nanmean(list(values.values()))
                            ),
                        }
                        row.update(values)
                        summary_rows.append(row)
        write_csv(summary_rows, list(summary_rows[0]), run_dir / "summary.csv")
        position = {
            c: float(
                np.mean(by_order[f"{c}_target_first"] - by_order[f"{c}_anchor_first"])
            )
            for c in ("real", "nonce")
        }
        metadata["mean_target_first_minus_anchor_first"] = position

        html_path = write_html(
            run_dir / config["html_name"],
            title=config["title"],
            items=item_rows,
            results=results,
            categories=category_names,
            anchors=metadata["anchors"],
            example_prompts=metadata["example_prompts"],
            labels={
                "ambiguity": AMBIGUITY_LABELS,
                "metric": METRIC_LABELS,
                "score": SCORE_LABELS,
            },
            nonce_category=config["nonce_category"],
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
