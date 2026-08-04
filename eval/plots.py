"""Router heatmaps (per backbone, separate grids).

plot_router_heatmap draws a [num_layers x num_conditions] matrix of a router metric
(normalized entropy or CV), with a column of per-condition layer-mean values appended.
"""
from __future__ import annotations

from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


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
