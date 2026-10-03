"""Router utilization figures.

plot_router_heatmap draws a [num_layers x num_conditions] matrix of a router metric
(normalized entropy or CV), with a column of per-condition layer-mean values appended.

plot_router_balance draws one box+strip group per condition (points = seeds) for a
scalar router metric (usage CV, hard-load CV, normalized entropy, or KL-to-prior) on
one (backbone, ft->eval) cell -- the multi-seed expert-utilization comparison.

plot_router_layerwise draws mean +/- seed-SD lines across MoE layers, one line per
condition, for a per-layer router metric (e.g. KL-to-prior).

Condition colors/markers are fixed (never auto-cycled) so the same condition always
reads as the same color/marker across every figure in the paper.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed left-to-right condition order and per-condition color/marker/linestyle, shared
# by every router figure. Colors are the first 6 slots of the validated categorical
# palette (dataviz skill, references/palette.md), kept in their documented order so
# adjacent-pair colorblind-safety holds. Marker/linestyle are distinct per condition
# too, so figures stay legible if printed in grayscale.
CONDITION_ORDER = ("base", "ce", "switch", "dipen_uniform", "dipen_anchor", "dipen_token")
CONDITION_LABEL = {
    "base": "Base", "ce": "CE", "switch": "Switch",
    "dipen_uniform": "Di-Pen (uniform)", "dipen_anchor": "Di-Pen (anchor)",
    "dipen_token": "Di-Pen (token)",
}
CONDITION_COLOR = {
    "base": "#2a78d6", "ce": "#eb6834", "switch": "#1baf7a",
    "dipen_uniform": "#eda100", "dipen_anchor": "#e87ba4", "dipen_token": "#008300",
}
CONDITION_MARKER = {
    "base": "o", "ce": "s", "switch": "^",
    "dipen_uniform": "D", "dipen_anchor": "P", "dipen_token": "X",
}
CONDITION_LINESTYLE = {
    "base": "-", "ce": "--", "switch": ":",
    "dipen_uniform": "-.", "dipen_anchor": (0, (3, 1, 1, 1)), "dipen_token": (0, (5, 1)),
}


def _ordered(conditions) -> List[str]:
    present = set(conditions)
    return [c for c in CONDITION_ORDER if c in present]


def plot_router_heatmap(
    matrix: List[List[float]],
    col_labels: List[str],
    title: str,
    out_path: str,
    metric_label: str = "normalized entropy",
) -> None:
    arr = np.array(matrix, dtype=float)  # [num_layers, num_conditions]
    if arr.size == 0:
        print("Skip heatmap (empty): {}".format(title))
        return

    num_layers, num_cols = arr.shape
    fig_h = max(4.0, num_layers * 0.18)
    fig_w = max(4.0, num_cols * 1.4 + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(arr, aspect="auto", cmap="viridis")
    ax.set_xticks(range(num_cols))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(num_layers))
    ax.set_yticklabels(["L{}".format(i) for i in range(num_layers)], fontsize=6)
    ax.set_xlabel("condition")
    ax.set_ylabel("MoE layer")
    ax.set_title(title, fontsize=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(metric_label)

    means = np.nanmean(arr, axis=0)
    for j, m in enumerate(means):
        ax.text(j, num_layers + 0.6, "mean\n{:.3f}".format(m),
                ha="center", va="top", fontsize=7, color="black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote {}".format(out_path))


def plot_router_balance(
    values_by_condition: Dict[str, Sequence[float]],
    title: str,
    out_path: str,
    metric_label: str = "usage CV",
    higher_is_better: Optional[bool] = None,
) -> None:
    """One box + jittered seed points per condition, in the fixed condition order.

    values_by_condition: {condition: [one value per seed]}. This is the multi-seed
    expert-utilization comparison -- how tightly a metric clusters across seeds for
    base vs ce vs switch vs each Di-Pen variant, on one (backbone, ft->eval, split)
    cell.
    """
    conds = _ordered(k for k, v in values_by_condition.items() if v)
    if not conds:
        print("Skip router balance (empty): {}".format(title))
        return

    fig, ax = plt.subplots(figsize=(max(4.0, 1.1 * len(conds) + 1.5), 3.6))
    rng = np.random.default_rng(0)
    for i, cond in enumerate(conds):
        vals = np.asarray(values_by_condition[cond], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        color = CONDITION_COLOR[cond]
        bp = ax.boxplot(
            vals, positions=[i], widths=0.5, patch_artist=True, showfliers=False,
            medianprops=dict(color="black", linewidth=1.2),
            boxprops=dict(facecolor=color, edgecolor=color, alpha=0.25, linewidth=1.2),
            whiskerprops=dict(color=color, linewidth=1.2),
            capprops=dict(color=color, linewidth=1.2),
        )
        del bp
        jitter = (rng.random(vals.size) - 0.5) * 0.18
        ax.scatter(
            np.full(vals.size, i) + jitter, vals, marker=CONDITION_MARKER[cond],
            s=26, facecolors=color, edgecolors="white", linewidths=0.6, zorder=3,
        )

    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([CONDITION_LABEL[c] for c in conds], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(metric_label)
    suffix = ""
    if higher_is_better is not None:
        suffix = "  (↑ better)" if higher_is_better else "  (↓ better)"
    ax.set_title(title + suffix, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="0.85", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote {}".format(out_path))


def plot_router_layerwise(
    layer_values_by_condition: Dict[str, Sequence[Sequence[float]]],
    title: str,
    out_path: str,
    metric_label: str = "KL(usage || prior)",
) -> None:
    """Mean +/- seed-SD line per condition, across MoE layers.

    layer_values_by_condition: {condition: [[per-layer values] for each seed]}, all
    seeds for a condition sharing the same number of layers.
    """
    conds = _ordered(k for k, v in layer_values_by_condition.items() if v)
    if not conds:
        print("Skip router layerwise (empty): {}".format(title))
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for cond in conds:
        arr = np.asarray(layer_values_by_condition[cond], dtype=float)  # [n_seeds, n_layers]
        if arr.size == 0:
            continue
        mean = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0) if arr.shape[0] > 1 else np.zeros_like(mean)
        layers = np.arange(mean.shape[0])
        color = CONDITION_COLOR[cond]
        ax.plot(
            layers, mean, color=color, linestyle=CONDITION_LINESTYLE[cond],
            marker=CONDITION_MARKER[cond], markersize=3.5, linewidth=1.6,
            label=CONDITION_LABEL[cond], zorder=3,
        )
        ax.fill_between(layers, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0, zorder=2)

    ax.set_xlabel("MoE layer")
    ax.set_ylabel(metric_label)
    ax.set_title(title, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="0.85", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote {}".format(out_path))
