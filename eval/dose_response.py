"""Dose-response ablation: Di-Pen vs KL anchoring at matched near-prior stiffness (round 2, H1).

Regime stress_e5r10 (OpenBookQA, 5 epochs, router learning rate 1e-3), where plain fine-tuning starves
experts, on both backbones. Pairs (Di-Pen lambda, KL lambda = 100 x Di-Pen lambda) have the same curvature
at the prior near balance (alpha^2 psi'(alpha/N) ~ 108 N). Prediction fixed before the runs: at weak
strengths the KL divergences let the most-pressured experts starve while Di-Pen's 1/x^2 barrier keeps them in
use; at strong strengths the penalties coincide. The DeepSeekMoE curve was extended to two weaker pairs
(1e-5 and 3e-5) on 2026-11-23 because its anchors were not yet overcome at 1e-4.

Per run, on the two ARC test sets (mean of the two):
  worst    min_{l,j} u_lj / u_base_lj (the most starved expert relative to the pretrained model)
  starved  share of (layer, expert) cells with u/u_base < 0.5 (%)
  minu     lowest absolute usage min_{l,j} u_lj
  zone     share of cells above 1/(2 alpha) in the base model and below it after fine-tuning (%)
  drift    routing drift D;  acc  accuracy (%)
Writes eval/analysis/final/dose_response{,_deepseekmoe}.{json,md} and paper/fig_dose_response.pdf (both
backbones, one row each).
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import _load_anchor_prior, dirichlet_kl_np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "analysis", "final")
PAPER = os.path.join(os.path.dirname(HERE), "paper")
FT, STAGE = "openbookqa", "stress_e5r10"
BACKBONES = (("qwen", "Qwen1.5-MoE"), ("deepseekmoe", "DeepSeekMoE"))
EVS = ("arc_easy", "arc_challenge")
PAIRS = [(1e-5, 0.001), (3e-5, 0.003), (1e-4, 0.01), (3e-4, 0.03), (1e-3, 0.1), (1e-2, 1.0), (1e-1, 10.0)]
SEEDS = (40, 41, 42)
ALPHA = 70.0
ZONE = 1.0 / (2 * ALPHA)  # barrier zone of Proposition 1: usage below 1/(2 alpha)
KEYS = ("worst", "starved", "minu", "zone", "drift", "acc")
METHODS = (("dipen", "dipen_anchor"), ("kl", "kl_anchor"), ("klrev", "klrev_anchor"))
BLUE, ORANGE, AQUA, GRAY = "#1f77b4", "#eb6834", "#1baf7a", "#7f7f7f"  # Di-Pen, forward KL, reverse KL, CE ref


def run_metrics(bb, cond, cid, seed):
    prior = np.asarray(_load_anchor_prior(bb, FT), float)
    vals = []
    for ev in EVS:
        f = os.path.join(RES, STAGE, bb, "test", ev, "{}__ft-{}__{}__seed{}.json".format(cond, FT, cid, seed))
        if not os.path.exists(f):
            return None
        r = json.load(open(f))
        bu = np.asarray(json.load(open(os.path.join(RES, "base", bb, "test", ev, "base.json")))["router"]["usage_per_layer"])
        u = np.asarray(r["router"]["usage_per_layer"])
        q = u / bu
        vals.append({"acc": 100 * r["metrics"]["accuracy"], "worst": float(q.min()), "starved": 100 * float((q < 0.5).mean()),
                     "minu": float(u.min()), "zone": 100 * float(((u < ZONE) & (bu >= ZONE)).mean()),
                     "drift": float(np.mean(dirichlet_kl_np(u, prior, ALPHA)) - np.mean(dirichlet_kl_np(bu, prior, ALPHA)))})
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}


def cid(lam):
    return "lam{:g}".format(lam)


def analyze(bb):
    rows = []
    for ld, lk in PAIRS:
        for s in SEEDS:
            r = {m: run_metrics(bb, cond, cid(ld if m == "dipen" else lk), s) for m, cond in METHODS}
            if r["dipen"] and r["kl"]:
                rows.append({"lam_dipen": ld, "lam_kl": lk, "seed": s, **r})
    ce = [m for m in (run_metrics(bb, "ce", "default", s) for s in SEEDS) if m]
    ce_mean = {k: float(np.mean([m[k] for m in ce])) for k in ce[0]} if ce else None
    agg = []
    for ld, lk in PAIRS:
        rr = [r for r in rows if r["lam_dipen"] == ld]
        if not rr:
            continue
        a = {}
        for m, _ in METHODS:
            v = [r[m] for r in rr if r.get(m)]
            for k in KEYS:
                a[f"{m}_{k}"] = (float(np.mean([x[k] for x in v])), float(np.std([x[k] for x in v], ddof=1)) if len(v) > 1 else 0.0) if v else None
        agg.append((ld, lk, len(rr), a))

    suf = "" if bb == "qwen" else "_" + bb
    os.makedirs(OUT, exist_ok=True)
    json.dump({"rows": rows, "ce": ce_mean, "n_ce_seeds": len(ce), "zone": ZONE,
               "agg": [{"lam_dipen": ld, "lam_kl": lk, "n": n, **a} for ld, lk, n, a in agg]},
              open(os.path.join(OUT, "dose_response" + suf + ".json"), "w"), indent=1)
    f = lambda v, fmt: "-" if v is None else fmt.format(*v)  # noqa: E731
    md = ["# Dose-response: Di-Pen vs KL at matched stiffness ({}, {} -> ARC, 5 ep, router LR 1e-3)".format(bb, FT), ""]
    if ce_mean:
        md += ["CE ({} seeds): acc {:.2f}, worst {:.3f}, starved {:.2f}%, min usage {:.4f}, newly in zone {:.2f}%, drift {:.2f}".format(
            len(ce), ce_mean["acc"], ce_mean["worst"], ce_mean["starved"], ce_mean["minu"], ce_mean["zone"], ce_mean["drift"]), ""]
    md += ["Columns per metric: Di-Pen / forward KL / reverse KL.", "",
           "| Di-Pen lam | KL lam | n | worst | starved % | min usage | newly in zone % | drift | acc |",
           "|---|---|---|---|---|---|---|---|---|"]
    fmts = {"worst": "{:.3f}", "starved": "{:.2f}", "minu": "{:.4f}", "zone": "{:.2f}", "drift": "{:.2f}", "acc": "{:.2f}±{:.2f}"}
    for ld, lk, n, a in agg:
        cells = [" / ".join(f(a[f"{m}_{k}"] if k == "acc" else (a[f"{m}_{k}"] or (None,))[:1] if a[f"{m}_{k}"] else None, fmts[k])
                            for m, _ in METHODS) for k in KEYS]
        md.append("| {:g} | {:g} | {} | {} |".format(ld, lk, n, " | ".join(cells)))
    open(os.path.join(OUT, "dose_response" + suf + ".md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    return rows, agg, ce_mean


def main():
    data = {bb: analyze(bb) for bb, _ in BACKBONES}
    # figure: one row per backbone, four panels sharing the strength axis; per-seed points + mean line
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.9), constrained_layout=True, sharex=True)
    panels = (("worst", "most starved expert, $u/u_{\\mathrm{base}}$"),
              ("minu", "lowest usage $\\min_{l,j} u_{lj}$"),
              ("drift", "routing drift $D$"),
              ("acc", "transfer accuracy (%)"))
    for row, (bb, name) in zip(axes, BACKBONES):
        rows, agg, ce_mean = data[bb]
        x_all = [ld for ld, _, _, _ in agg]
        for ax, (key, ylab) in zip(row, panels):
            for m, col, mk, lab in (("dipen", BLUE, "o", "Di-Pen"), ("kl", ORANGE, "s", "KL$(\\bar{p}\\,\\|\\,m)$"),
                                    ("klrev", AQUA, "^", "KL$(m\\,\\|\\,\\bar{p})$")):
                for r in (r for r in rows if r.get(m)):
                    ax.scatter(r["lam_dipen"], r[m][key], s=9, color=col, marker=mk, alpha=0.45, lw=0)
                pts = [(ld, a[f"{m}_{key}"][0]) for ld, _, _, a in agg if a.get(f"{m}_{key}")]
                ax.plot(*zip(*pts), color=col, lw=1.5, marker=mk, ms=4, label=lab)
            if key == "drift":
                ax.axhline(0.0, color="#bdbdbd", lw=0.6)
                ax.annotate("CE: {:.1f}\n(off scale)".format(ce_mean[key]), xy=(0.98, 0.6), xycoords="axes fraction",
                            ha="right", va="center", color="#4d4d4d", fontsize=7)
            else:
                ax.axhline(ce_mean[key], color=GRAY, lw=1.0, ls="--")
                ax.annotate("CE", (x_all[-1], ce_mean[key]), xytext=(0, 3), textcoords="offset points",
                            ha="right", color="#4d4d4d", fontsize=7)
            if key == "minu":
                ax.axhline(ZONE, color="#4d4d4d", lw=0.8, ls=":")
                ax.annotate("$1/(2\\alpha)$: barrier zone below", xy=(0.98, ZONE), xycoords=("axes fraction", "data"),
                            xytext=(0, 2), textcoords="offset points", ha="right", va="bottom", color="#4d4d4d", fontsize=6.5)
                ax.set_ylim(0.0, 0.0082)
            ax.set_xscale("log")
            ax.grid(True, which="major", color="#e6e6e6", lw=0.5)
            ax.tick_params(length=2)
            ax.set_ylabel(ylab, fontsize=7)
        row[0].set_title(name, loc="left", fontsize=8, fontweight="bold")
    for ax in axes[1]:
        ax.set_xlabel("Di-Pen $\\lambda$ (KL $\\lambda$ = 100$\\times$)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, fontsize=7)
    os.makedirs(PAPER, exist_ok=True)
    fig.savefig(os.path.join(PAPER, "fig_dose_response.pdf"))
    fig.savefig(os.path.join(OUT, "fig_dose_response.png"), dpi=200)
    print("wrote", os.path.join(PAPER, "fig_dose_response.pdf"))


if __name__ == "__main__":
    main()
