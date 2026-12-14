"""PNG of the steered choice score against alpha.

One panel per metric (Spearman with typicality, slope on typicality, mean
score), for the score (real − nonce), the mean over the categories. One line
for the probe direction. With one random direction, one line for it; with
more (significance.csv), the 95% range and the median of the random
directions, and an asterisk at each probe point with p_alphas < alpha (the
change from alpha = 0, two-sided, corrected over the alpha values). The
style is the same as the figures of loo_probe_png.py.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from typicality_linearity.loo_probe_png import NULL_BAND_STYLES, save_figure

PANELS = [
    ("spearman", "Spearman ρ with typicality"),
    ("slope", "Slope, nats per unit of typicality"),
    ("mean", "Mean score, nats"),
]
LINES = [
    ("probe", "Category probe", "#2563eb", "-", "o"),
    ("random", "Random direction", "#6b7280", "--", "s"),
]


def alpha_series(summary, direction, metric, ambiguity, score_kind="score"):
    """Return (alphas, values) of the mean over the categories, by alpha."""
    points = sorted(
        (float(row["alpha"]), float(row["mean_over_categories"]))
        for row in summary
        if row["direction"] == direction
        and row["metric"] == metric
        and row["ambiguity"] == ambiguity
        and row["score_kind"] == score_kind
    )
    return [a for a, _ in points], [v for _, v in points]


def null_series(significance, metric, ambiguity, score_kind="score", scope="mean"):
    """Return (alphas, q025, q500, q975, p_alphas, n_random) from significance
    rows."""
    points = sorted(
        (
            float(r["alpha"]),
            float(r["null_q025"]),
            float(r["null_q500"]),
            float(r["null_q975"]),
            float(r["p_alphas"]),
            int(r["n_random"]),
        )
        for r in significance
        if r["metric"] == metric
        and r["ambiguity"] == ambiguity
        and r["score_kind"] == score_kind
        and r["scope"] == scope
    )
    columns = list(zip(*points))
    return [list(c) for c in columns[:5]] + [columns[5][0]]


def plot_alpha_figure(
    summary,
    ambiguity,
    model_name,
    layer,
    score_kind="score",
    significance=None,
    steer_text="the last context token",
    alpha_level=0.05,
):
    metrics = {row["metric"] for row in summary}
    panels = [(m, label) for m, label in PANELS if m in metrics]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.2), dpi=200)
    if len(panels) == 1:
        axes = [axes]
    for ax, (metric, label) in zip(axes, panels):
        lines = LINES
        if significance is not None:
            alphas, low, median, high, p_alphas, n_random = null_series(
                significance, metric, ambiguity, score_kind
            )
            ax.fill_between(
                alphas,
                low,
                high,
                label=f"{n_random} random directions, 95% range",
                **NULL_BAND_STYLES[0.95],
            )
            ax.plot(
                alphas,
                median,
                color="#6b7280",
                linestyle="--",
                linewidth=1.2,
                label="Random directions, median",
            )
            lines = [line for line in LINES if line[0] == "probe"]
        for direction, name, color, linestyle, marker in lines:
            alphas, values = alpha_series(
                summary, direction, metric, ambiguity, score_kind
            )
            if not alphas:
                continue
            ax.plot(
                alphas,
                values,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=5,
                linewidth=2,
                label=name,
            )
            if significance is not None and direction == "probe":
                # An asterisk at each significant point, on the side away
                # from the random median.
                for a, v, m, p in zip(alphas, values, median, p_alphas):
                    if not p < alpha_level:
                        continue
                    above = v >= m
                    ax.annotate(
                        "*",
                        (a, v),
                        xytext=(0, 6 if above else -6),
                        textcoords="offset points",
                        ha="center",
                        va="bottom" if above else "top",
                        annotation_clip=False,
                        fontsize=14,
                        fontweight="bold",
                        color=color,
                    )
        ax.margins(y=0.08)
        ax.axvline(0, color="#9ca3af", linewidth=0.8, linestyle=":")
        ax.set_title(label, loc="left", fontsize=11)
        ax.set_xlabel("Steering α (fraction of ‖h‖)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        ax.set_axisbelow(True)

    fig.suptitle(
        f"Steering the typicality choice at layer {layer} ({model_name})",
        x=0.01,
        y=0.99,
        ha="left",
        va="top",
        fontsize=13,
    )
    fig.text(
        0.01,
        0.915,
        f"Score = real − nonce, mean over the categories. Steered at {steer_text}."
        + (
            f" * p < {alpha_level} against the random directions (change from"
            " α = 0, two-sided, corrected over α)."
            if significance is not None
            else ""
        ),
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
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    return fig


def category_series(significance, metric, ambiguity, category, score_kind="score"):
    """Return (alphas, probe values, q025, q500, q975, p_alphas, n_random) of
    one category from significance rows."""
    rows = sorted(
        (
            r
            for r in significance
            if r["metric"] == metric
            and r["ambiguity"] == ambiguity
            and r["score_kind"] == score_kind
            and r["scope"] == category
        ),
        key=lambda r: float(r["alpha"]),
    )
    columns = [
        [float(r[key]) for r in rows]
        for key in (
            "alpha",
            "observed",
            "null_q025",
            "null_q500",
            "null_q975",
            "p_alphas",
        )
    ]
    return columns + [int(rows[0]["n_random"])]


def plot_category_figure(
    significance,
    ambiguity,
    model_name,
    layer,
    metric="mean",
    score_kind="score",
    steer_text="the last context token",
    alpha_level=0.05,
    n_columns=5,
):
    """One panel per category: the probe and the null region of the random
    directions against alpha, for one metric."""
    categories = []
    for r in significance:
        if r["scope"] != "mean" and r["scope"] not in categories:
            categories.append(r["scope"])
    n_rows = -(-len(categories) // n_columns)
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(3.3 * n_columns, 2.9 * n_rows + 1.0),
        dpi=200,
        squeeze=False,
    )
    color = LINES[0][2]
    for k, ax in enumerate(axes.flat):
        if k >= len(categories):
            ax.set_visible(False)
            continue
        category = categories[k]
        alphas, values, low, median, high, p_alphas, n_random = category_series(
            significance, metric, ambiguity, category, score_kind
        )
        ax.fill_between(
            alphas,
            low,
            high,
            label=f"{n_random} random directions, 95% range",
            **NULL_BAND_STYLES[0.95],
        )
        ax.plot(
            alphas,
            median,
            color="#6b7280",
            linestyle="--",
            linewidth=1.1,
            label="Random directions, median",
        )
        ax.plot(
            alphas,
            values,
            color=color,
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            label="Category probe",
        )
        for a, v, m, p in zip(alphas, values, median, p_alphas):
            if not p < alpha_level:
                continue
            above = v >= m
            ax.annotate(
                "*",
                (a, v),
                xytext=(0, 4 if above else -4),
                textcoords="offset points",
                ha="center",
                va="bottom" if above else "top",
                annotation_clip=False,
                fontsize=13,
                fontweight="bold",
                color=color,
            )
        ax.margins(y=0.1)
        ax.axvline(0, color="#9ca3af", linewidth=0.8, linestyle=":")
        ax.axhline(0, color="#d1d5db", linewidth=0.8)
        ax.set_title(category.capitalize(), loc="left", fontsize=11)
        largest = max(abs(a) for a in alphas)
        ax.set_xticks([-largest, -largest / 2, 0, largest / 2, largest])
        ax.tick_params(labelsize=8)
        if k // n_columns == n_rows - 1:
            ax.set_xlabel("Steering α (fraction of ‖h‖)", fontsize=9)
        if k % n_columns == 0:
            ax.set_ylabel(dict(PANELS).get(metric, metric), fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        ax.set_axisbelow(True)

    title = dict(PANELS).get(metric, metric).split(",")[0].lower()
    fig.suptitle(
        f"Steering the typicality choice at layer {layer}: {title} by category"
        f" ({model_name})",
        x=0.01,
        y=0.99,
        ha="left",
        va="top",
        fontsize=13,
    )
    fig.text(
        0.01,
        1 - 0.42 / fig.get_figheight(),
        f"Score = real − nonce. Steered at {steer_text}. * p < {alpha_level}"
        " against the random directions (change from α = 0, two-sided,"
        " corrected over α).",
        ha="left",
        va="top",
        fontsize=9,
        color="#4b5563",
    )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(labels),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(
        rect=(0, 0.35 / fig.get_figheight(), 1, 1 - 0.5 / fig.get_figheight())
    )
    return fig


def save_category_figure(significance, path, ambiguity, model_name, layer, **kwargs):
    fig = plot_category_figure(significance, ambiguity, model_name, layer, **kwargs)
    return save_figure(fig, path)


def save_alpha_figure(
    summary,
    path,
    ambiguity,
    model_name,
    layer,
    significance=None,
    steer_text="the last context token",
):
    fig = plot_alpha_figure(
        summary,
        ambiguity,
        model_name,
        layer,
        significance=significance,
        steer_text=steer_text,
    )
    return save_figure(fig, path)
