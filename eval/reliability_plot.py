"""Reliability diagrams of the final runs (R2-5), pooled over the eight multiple-choice test pairs and
the five seeds of each method; the base model is pooled over the same pairs. GSM8K is left out because
its confidence is a length-normalized sequence probability, not a probability over answer options.

Writes paper/fig_reliability.pdf.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_numbers import BBS, METHODS, load_final, pairs
from routing_strength import BB_NAME, COLOR, M_NAME, PAPER

BINS = 15


def collect(bb):
    runs, base = load_final(bb)
    conf, corr = {m: [] for m in ("base",) + METHODS}, {m: [] for m in ("base",) + METHODS}
    for ft, ev in pairs():
        if ev == "gsm8k":
            continue
        conf["base"].append(base[ev]["per_example"]["conf"]), corr["base"].append(base[ev]["per_example"]["correct"])
        for m in METHODS:
            for r in runs[(ft, ev, m)].values():
                conf[m].append(r["per_example"]["conf"]), corr[m].append(r["per_example"]["correct"])
    return {m: (np.concatenate(conf[m]), np.concatenate(corr[m])) for m in conf}


def curve(c, y):
    edges = np.linspace(0, 1, BINS + 1)
    idx = np.clip(np.digitize(c, edges[1:-1]), 0, BINS - 1)
    xs, ys, ns = [], [], []
    for b in range(BINS):
        s = idx == b
        if s.sum() >= 30:
            xs.append(c[s].mean()), ys.append(y[s].mean()), ns.append(s.sum())
    ece = sum(abs(c[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(BINS) if (idx == b).any()) / len(c)
    return np.asarray(xs), np.asarray(ys), ece


def main():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    col = dict(COLOR, base="#2ca02c")
    name = dict(M_NAME, base="Base")
    for ax, bb in zip(axes, BBS):
        data = collect(bb)
        ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls="--")
        for m in ("base",) + METHODS:
            x, y, e = curve(*data[m])
            ax.plot(x, y, marker="o", ms=2.5, lw=1.2, color=col[m], label="{} (ECE {:.3f})".format(name[m], e))
        ax.set_xlim(0.2, 1.0), ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("confidence"), ax.set_title(BB_NAME[bb]), ax.grid(alpha=0.3)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "fig_reliability.pdf"))


if __name__ == "__main__":
    main()
