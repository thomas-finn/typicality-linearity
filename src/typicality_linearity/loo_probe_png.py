"""Static PNG figures of a metric over the layers, from significance.csv.

The figure is the "Over layers" view of the HTML pages: for one category (or
the mean over the categories), one metric and one ambiguity setting, one or
more lines over the layers, with the 95% range of the permutation null of
the first line (from significance.csv), and its 99% range if the run's
nulls.npz is given. All points have the same style; the corrected p-values
are in significance.csv.

A line set (LINE_SETS) gives, for each line, the columns that select its
rows of significance.csv and its style:
- "loo_probe": the typicality probe and the nonce control of the
  leave-one-out probe experiment
- "eval_prompts_loo": the leave-one-out probe of the evaluation prompt
  experiment, the mean over the evaluation prompts
"""

import csv
import math
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from typicality_linearity.global_probe_experiment import METRIC_CHANCE

METRIC_LABELS = {
    "spearman": "Spearman ρ",
    "pearson": "Pearson r",
    "wilcoxon_auc": "AUC (top vs bottom third)",
}

AMBIGUITY_LABELS = {
    "include": "all items",
    "exclude_core": "ambiguous core excluded",
}

LINE_SETS = {
    "loo_probe": {
        "description": "Leave-one-out probe",
        # The key in nulls.npz of the null of the first line.
        "null_key": "real/{ambiguity}/{metric}",
        "lines": [
            {
                "match": {"source": "real"},
                "label": "Typicality probe",
                "color": "#2563eb",
                "marker": "o",
                "linestyle": "-",
            },
            {
                "match": {"source": "nonce"},
                "label": "Nonce control",
                "color": "#d97706",
                "marker": "D",
                "linestyle": "--",
            },
        ],
    },
    "eval_prompts_loo": {
        "description": (
            "Leave-one-out probe trained on the 15 training prompts, "
            "mean over the 3 evaluation prompts"
        ),
        "null_key": "loo/{ambiguity}/{metric}",
        "lines": [
            {
                "match": {"mode": "loo", "eval_prompt": "mean"},
                "label": "Leave-one-out probe, evaluation prompts",
                "color": "#2563eb",
                "marker": "o",
                "linestyle": "-",
            },
        ],
    },
}

# The null ranges, widest first. 95%: a darker fill. 99%: a light fill with a
# dashed outline, so its edges are clear where the band is thin. Opaque
# colours, so the bands do not add up.
NULL_LEVELS = (0.99, 0.95)
NULL_BAND_STYLES = {
    0.95: {"facecolor": "#c3c8d0", "edgecolor": "none", "linewidth": 0},
    0.99: {
        "facecolor": "#eceef2",
        "edgecolor": "#8b93a1",
        "linewidth": 0.9,
        "linestyle": (0, (3, 2)),
    },
}


def to_float(text):
    return math.nan if text == "" else float(text)


def read_significance(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def layer_series(rows, match, ambiguity, metric, scope):
    """Return a dict of lists over the layers, sorted by layer.

    match: {column: value}, the other columns that select the rows.
    """
    wanted = dict(match, ambiguity=ambiguity, metric=metric, scope=scope)
    selected = [r for r in rows if all(r[k] == v for k, v in wanted.items())]
    if not selected:
        raise ValueError(f"No rows for {wanted}")
    selected.sort(key=lambda r: int(r["layer"]))
    series = {"layer": [int(r["layer"]) for r in selected]}
    for key in ["observed", "null_q025", "null_q500", "null_q975", "p_layers"]:
        series[key] = [to_float(r[key]) for r in selected]
    return series


def null_bands(null_values, levels=NULL_LEVELS):
    """Return {level: (low, high)}, each an array over the layers, from the
    permutation values (n_permutations, n_layers). NaN where there are no
    values."""
    bands = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for level in levels:
            tail = (1 - level) / 2
            low, high = np.nanquantile(null_values, [tail, 1 - tail], axis=0)
            bands[level] = (low, high)
    return bands


def draw_null_bands(ax, layers, bands):
    """Fill the null ranges, widest first."""
    for level in sorted(bands, reverse=True):
        low, high = bands[level]
        ax.fill_between(
            layers,
            low,
            high,
            label=f"Permutation null, {level:.0%} range",
            **NULL_BAND_STYLES[level],
        )


def scope_index(rows, match, ambiguity, metric, scope):
    """Return the index of scope on the last axis of nulls.npz: the scopes in
    the order of significance.csv (the categories, then "mean")."""
    wanted = dict(match, ambiguity=ambiguity, metric=metric)
    scopes = list(
        dict.fromkeys(
            r["scope"] for r in rows if all(r[k] == v for k, v in wanted.items())
        )
    )
    return scopes.index(scope), len(scopes)


def scope_title(scope):
    if scope == "mean":
        return "Mean over categories"
    return scope.capitalize()


def draw_over_layers(
    ax,
    rows,
    scope,
    metric,
    ambiguity,
    tick_step=2,
    line_set="loo_probe",
    nulls=None,
):
    """Draw the metric over the layers for one scope on the axis.

    nulls: the run's nulls.npz (for the 99% range), or None (95% range only).
    """
    lines = LINE_SETS[line_set]["lines"]
    all_series = [
        layer_series(rows, line["match"], ambiguity, metric, scope) for line in lines
    ]
    first = all_series[0]
    layers = first["layer"]

    if nulls is None:
        bands = {0.95: (first["null_q025"], first["null_q975"])}
    else:
        key = LINE_SETS[line_set]["null_key"].format(ambiguity=ambiguity, metric=metric)
        index, n_scopes = scope_index(rows, lines[0]["match"], ambiguity, metric, scope)
        values = nulls[key]
        if values.shape[1:] != (len(layers), n_scopes):
            raise ValueError(f"nulls.npz {key}: {values.shape}")
        bands = null_bands(values[:, :, index])
    draw_null_bands(ax, layers, bands)
    ax.axhline(METRIC_CHANCE[metric], color="#9ca3af", linewidth=0.8, linestyle=":")

    for style, series in zip(lines, all_series):
        ax.plot(
            layers,
            series["observed"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2,
            label=style["label"],
        )
        ax.scatter(
            layers,
            series["observed"],
            marker=style["marker"],
            s=36,
            facecolors=style["color"],
            edgecolors=style["color"],
            linewidths=1.5,
            zorder=3,
        )

    style_layer_axis(ax, layers, tick_step)


def style_layer_axis(ax, layers, tick_step=2):
    """The layer axis and the style shared by all the over-layers figures."""
    ax.set_xlabel("Layer")
    ax.set_xticks(layers[::tick_step])
    ax.set_xlim(layers[0] - 0.5, layers[-1] + 0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)


def subtitle(ambiguity, line_set="loo_probe"):
    return (
        f"{LINE_SETS[line_set]['description']}, "
        f"{AMBIGUITY_LABELS.get(ambiguity, ambiguity)}."
    )


def plot_over_layers(
    rows,
    scope,
    metric,
    ambiguity,
    model_name=None,
    line_set="loo_probe",
    nulls=None,
):
    """Make the over-layers figure for one scope. Return the figure."""
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    draw_over_layers(ax, rows, scope, metric, ambiguity, line_set=line_set, nulls=nulls)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))

    title = f"{scope_title(scope)}: {METRIC_LABELS.get(metric, metric)} over layers"
    if model_name:
        title = f"{title} ({model_name})"
    ax.set_title(title, loc="left", fontsize=12, pad=20)
    ax.text(
        0,
        1.02,
        subtitle(ambiguity, line_set),
        transform=ax.transAxes,
        fontsize=8,
        color="#4b5563",
        va="bottom",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout()
    return fig


def plot_over_layers_panels(
    rows,
    scopes,
    metric,
    ambiguity,
    model_name=None,
    line_set="loo_probe",
    nulls=None,
):
    """Make one figure with a panel for each scope, side by side.

    The panels share the y axis, so the values can be compared directly.
    """
    fig, axes = plt.subplots(
        1, len(scopes), figsize=(4.6 * len(scopes), 4.4), dpi=200, sharey=True
    )
    if len(scopes) == 1:
        axes = [axes]
    for ax, scope in zip(axes, scopes):
        draw_over_layers(
            ax,
            rows,
            scope,
            metric,
            ambiguity,
            tick_step=4,
            line_set=line_set,
            nulls=nulls,
        )
        ax.set_title(scope_title(scope), loc="left", fontsize=11)
    axes[0].set_ylabel(METRIC_LABELS.get(metric, metric))
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False)
        ax.spines["left"].set_visible(False)

    title = f"{METRIC_LABELS.get(metric, metric)} over layers"
    if model_name:
        title = f"{title} ({model_name})"
    fig.suptitle(title, x=0.01, y=0.99, ha="left", va="top", fontsize=13)
    fig.text(
        0.01,
        0.925,
        subtitle(ambiguity, line_set),
        ha="left",
        va="top",
        fontsize=9,
        color="#4b5563",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(labels),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    return fig


def save_figure(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def save_over_layers(
    rows,
    scope,
    metric,
    ambiguity,
    path,
    model_name=None,
    line_set="loo_probe",
    nulls=None,
):
    fig = plot_over_layers(rows, scope, metric, ambiguity, model_name, line_set, nulls)
    return save_figure(fig, path)


def save_over_layers_panels(
    rows,
    scopes,
    metric,
    ambiguity,
    path,
    model_name=None,
    line_set="loo_probe",
    nulls=None,
):
    fig = plot_over_layers_panels(
        rows, scopes, metric, ambiguity, model_name, line_set, nulls
    )
    return save_figure(fig, path)
