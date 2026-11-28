"""Typicality directions and pole word log-probs for pole steering.

The directions are difference-of-means directions on the cached activations
of the training prompts (see global_probe_experiment.load_points), at one
layer:

- category direction of c: for each prompt, the mean of the most typical
  1/n_groups of the kept items of c minus the mean of the least typical
  1/n_groups. Then the mean over the prompts, then normalised.
- general direction: for each prompt, the "per_category" pooled direction
  over all categories (the top and bottom 1/n_groups of each category, put
  together, see global_pooled_probe_experiment.pooled_category_direction).
  Then the mean over the prompts, then normalised.

Kept items: the items that the keep mask (ambiguity setting) keeps.
"""

import numpy as np

from typicality_linearity.global_pooled_probe_experiment import (
    pooled_category_direction,
)
from typicality_linearity.probes import fit_diff_of_means
from typicality_linearity.steering import unit

CATEGORY = "category"
GENERAL = "general"
SCOPES = (CATEGORY, GENERAL)


def category_directions(x_by_prompt, y, categories, keep, n_groups):
    """Return {category: unit direction (d,)}.

    x_by_prompt: list of arrays (n_points, d), one per prompt, same rows.
    y: typicality (higher is more typical). keep: bool mask of the rows to use.
    """
    categories = np.asarray(categories)
    y = np.asarray(y, dtype=np.float64)
    directions = {}
    for category in dict.fromkeys(categories.tolist()):
        rows = np.flatnonzero((categories == category) & keep)
        per_prompt = [
            fit_diff_of_means(x[rows], y[rows], n_groups) for x in x_by_prompt
        ]
        directions[category] = unit(np.mean(per_prompt, axis=0))
    return directions


def general_direction(x_by_prompt, y, categories, keep, n_groups):
    """Return the unit general direction (d,), pooled over categories and prompts."""
    categories = np.asarray(categories)
    y = np.asarray(y, dtype=np.float64)
    rows = np.flatnonzero(keep)
    per_prompt = [
        pooled_category_direction(x, rows, y, categories, n_groups, "per_category")
        for x in x_by_prompt
    ]
    return unit(np.mean(per_prompt, axis=0))


def direction_cosines(directions):
    """Return a list of (name a, name b, cosine) for each pair of unit directions."""
    names = list(directions)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            rows.append((a, b, float(np.dot(directions[a], directions[b]))))
    return rows


def pole_log_probs(logits, pole_ids):
    """Return the log-probs (batch, n_poles) of the pole tokens.

    logits: tensor (batch, vocab) at the blank. The softmax is over the full
    vocabulary.
    """
    import torch

    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return log_probs[:, pole_ids].cpu().numpy()
