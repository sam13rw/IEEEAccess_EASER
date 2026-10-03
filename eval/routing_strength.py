"""Pair-level and layer-level evidence for routing preservation and routing reproducibility.

For every backbone and fine-tune -> eval test pair (9 per backbone):
  drift       mean over seeds of KL[Dir(alpha u) || Dir(alpha m)] minus the base model's value,
              u = run's per-layer expert usage on the eval test set, m = empirical-Bayes prior.
  dispersion  mean over seeds of KL to the seed-mean usage (routing reproducibility).
Per run (35 per method and backbone): per-layer token top-K overlap with the pretrained router.
Per fine-tune dataset: seed SD of the token overlap.

Tests: sign test over the 18 (backbone, pair) units for drift and dispersion; Wilcoxon over the
35 paired runs per backbone for per-run drift; per layer, Wilcoxon over paired runs for overlap.

Writes eval/analysis/final/routing_strength.{json,md} and paper/fig_routing_*.pdf.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from analyze import _load_anchor_prior, dirichlet_kl_np
from retention_analysis import ALPHA, METHODS, OUT, RES, _load

PAPER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper")
BBS = ("qwen", "deepseekmoe")
BB_NAME = {"qwen": "Qwen1.5-MoE-A2.7B", "deepseekmoe": "DeepSeekMoE-16B"}
M_NAME = {"ce": "CE", "switch": "Switch", "dipen_anchor": "Di-Pen"}
COLOR = {"ce": "#7f7f7f", "switch": "#d62728", "dipen_anchor": "#1f77b4"}


def pair_metrics(bb):
    usage = defaultdict(dict)
    for r in _load(os.path.join(RES, "final", bb, "test", "*", "*.json")):
        u = (r.get("router") or {}).get("usage_per_layer")
        if u and r["condition"] in METHODS:
            usage[(r["fine_tune_dataset"], r["eval_dataset"])].setdefault(r["condition"], {})[r["seed"]] = np.asarray(u, dtype=np.float64)
    base_u = {r["eval_dataset"]: np.asarray(r["router"]["usage_per_layer"], dtype=np.float64)
              for r in _load(os.path.join(RES, "base", bb, "test", "*", "base.json"))
              if (r.get("router") or {}).get("usage_per_layer")}
    out, per_run = {}, defaultdict(dict)
    for (ft, ev), by_m in sorted(usage.items()):
        prior = np.asarray(_load_anchor_prior(bb, ft), dtype=np.float64)
        b = float(np.mean(dirichlet_kl_np(base_u[ev], prior, ALPHA)))
        row = {}
        for m, by in by_m.items():
            kl = {s: float(np.mean(dirichlet_kl_np(u, prior, ALPHA))) - b for s, u in by.items()}
            U = np.stack([by[s] for s in sorted(by)])
            mu = U.mean(0)
            disp_layer = np.mean([dirichlet_kl_np(u, mu, ALPHA) for u in U], axis=0)
            row[m] = {"drift": float(np.mean(list(kl.values()))), "dispersion": float(disp_layer.mean()),
                      "dispersion_layer": disp_layer.tolist(), "drift_layer":
                      (np.mean([dirichlet_kl_np(u, prior, ALPHA) for u in U], axis=0)
                       - dirichlet_kl_np(base_u[ev], prior, ALPHA)).tolist()}
            for s, v in kl.items():
                per_run[(ft, ev, s)][m] = v
        out["{}->{}".format(ft, ev)] = row
    return out, per_run


def overlap_runs(bb):
    ov = {}
    for r in _load(os.path.join(RES, "retention", "final", bb, "overlap", "*.json")):
        task = [v for k, v in r["targets"].items() if k != "mmlu:retention"]
        ov[(r["condition"], r["fine_tune_dataset"], r["seed"])] = {
            "task_layer": np.mean([v["overlap_per_layer"] for v in task], axis=0),
            "mmlu_layer": np.asarray(r["targets"]["mmlu:retention"]["overlap_per_layer"]),
            "task": float(np.mean([v["overlap_mean"] for v in task]))}
    return ov


def sign_p(wins, n):
    return float(stats.binomtest(wins, n, 0.5, alternative="greater").pvalue)


def main():
    res, md = {}, []
    figdata = {}
    for bb in BBS:
        pm, per_run = pair_metrics(bb)
        ov = overlap_runs(bb)
        R = {"pairs": pm}
        md.append("## " + bb)
        md.append("pair | " + " | ".join("drift {}".format(M_NAME[m]) for m in METHODS) + " | "
                  + " | ".join("disp {}".format(M_NAME[m]) for m in METHODS))
        for p, row in pm.items():
            md.append("{} | {} | {}".format(p, " | ".join("{:.3f}".format(row[m]["drift"]) for m in METHODS),
                                            " | ".join("{:.4f}".format(row[m]["dispersion"]) for m in METHODS)))
        for ref in ("ce", "switch"):
            for key in ("drift", "dispersion"):
                w = sum(row["dipen_anchor"][key] < row[ref][key] for row in pm.values())
                ratio = np.mean([row["dipen_anchor"][key] / row[ref][key] for row in pm.values() if row[ref][key] > 0])
                R["{}_vs_{}".format(key, ref)] = {"wins": int(w), "n": len(pm), "mean_ratio": float(ratio)}
                md.append("{} lower than {}: {}/{} pairs, mean ratio {:.2f}".format(key, ref, w, len(pm), ratio))
            d = np.asarray([v["dipen_anchor"] - v[ref] for v in per_run.values() if ref in v and "dipen_anchor" in v])
            R["run_drift_vs_{}".format(ref)] = {"wins": int((d < 0).sum()), "n": len(d), "wilcoxon_p": float(stats.wilcoxon(d).pvalue)}
            md.append("per-run drift lower than {}: {}/{} (Wilcoxon p={:.1e})".format(ref, (d < 0).sum(), len(d), stats.wilcoxon(d).pvalue))
        # Switch vs CE: does pulling towards uniform usage move the router away from its pretrained routing?
        w = sum(row["switch"]["drift"] > row["ce"]["drift"] for row in pm.values())
        d = np.asarray([v["switch"] - v["ce"] for v in per_run.values() if "switch" in v and "ce" in v])
        R["switch_drift_above_ce"] = {"pairs": int(w), "n": len(pm), "runs": int((d > 0).sum()), "n_runs": len(d),
                                      "wilcoxon_p": float(stats.wilcoxon(d).pvalue),
                                      "mean_ratio": float(np.mean([row["switch"]["drift"] / row["ce"]["drift"] for row in pm.values() if row["ce"]["drift"] > 0]))}
        md.append("Switch drift above CE: {}/{} pairs, {}/{} runs (Wilcoxon p={:.1e})".format(w, len(pm), (d > 0).sum(), len(d), stats.wilcoxon(d).pvalue))
        # changed token-expert assignments (1 - overlap), relative reduction by Di-Pen
        ch = {m: 1 - np.mean([v["task"] for (c, _, _), v in ov.items() if c == m]) for m in METHODS}
        R["changed_assignments"] = {m: float(ch[m]) for m in METHODS}
        md.append("changed assignments: " + ", ".join("{} {:.4f}".format(M_NAME[m], ch[m]) for m in METHODS)
                  + "; Di-Pen reduction vs CE {:.1%}, vs Switch {:.1%}".format(1 - ch["dipen_anchor"] / ch["ce"], 1 - ch["dipen_anchor"] / ch["switch"]))
        # per-layer overlap
        L = len(next(iter(ov.values()))["task_layer"])
        lay = {m: np.stack([v["task_layer"] for (c, _, _), v in sorted(ov.items()) if c == m]) for m in METHODS}
        for ref in ("ce", "switch"):
            keys = [(ft, s) for (c, ft, s) in ov if c == "dipen_anchor" and (ref, ft, s) in ov]
            D = np.stack([ov[("dipen_anchor", ft, s)]["task_layer"] - ov[(ref, ft, s)]["task_layer"] for ft, s in keys])
            ps = [stats.wilcoxon(D[:, l]).pvalue for l in range(L)]
            higher = int((D.mean(0) > 0).sum())
            sig = int(sum(p < 0.05 / L and D[:, l].mean() > 0 for l, p in enumerate(ps)))
            R["layers_vs_{}".format(ref)] = {"higher": higher, "bonferroni_sig_higher": sig, "L": L}
            md.append("token overlap higher than {} in {}/{} layers ({} significant after Bonferroni)".format(ref, higher, L, sig))
        # seed SD of overlap within a fine-tune dataset
        sd = {}
        for m in METHODS:
            byft = defaultdict(list)
            for (c, ft, s), v in ov.items():
                if c == m:
                    byft[ft].append(v["task"])
            sd[m] = {ft: float(np.std(x, ddof=1)) for ft, x in byft.items()}
        R["overlap_seed_sd"] = {m: float(np.mean(list(sd[m].values()))) for m in METHODS}
        for ref in ("ce", "switch"):
            w = sum(sd["dipen_anchor"][ft] < sd[ref][ft] for ft in sd[ref])
            R["overlap_seed_sd_vs_{}".format(ref)] = {"wins": int(w), "n": len(sd[ref])}
        md.append("seed SD of token overlap: " + ", ".join("{} {:.4f}".format(M_NAME[m], R["overlap_seed_sd"][m]) for m in METHODS)
                  + "; Di-Pen lower than CE in {}/7, than Switch in {}/7 fine-tune sets".format(
                      R["overlap_seed_sd_vs_ce"]["wins"], R["overlap_seed_sd_vs_switch"]["wins"]))
        res[bb] = R
        figdata[bb] = (pm, lay, ov)
        md.append("")
    # pooled sign tests over 18 (backbone, pair) units
    pooled = {}
    for ref in ("ce", "switch"):
        for key in ("drift", "dispersion"):
            w = sum(res[bb]["{}_vs_{}".format(key, ref)]["wins"] for bb in BBS)
            n = sum(res[bb]["{}_vs_{}".format(key, ref)]["n"] for bb in BBS)
            pooled["{}_vs_{}".format(key, ref)] = {"wins": w, "n": n, "sign_p": sign_p(w, n)}
            md.append("pooled {} lower than {}: {}/{} (sign test p={:.1e})".format(key, ref, w, n, sign_p(w, n)))
    w = sum(res[bb]["switch_drift_above_ce"]["pairs"] for bb in BBS)
    pooled["switch_drift_above_ce"] = {"wins": w, "n": 18, "sign_p": sign_p(w, 18)}
    md.append("pooled Switch drift above CE: {}/18 (sign test p={:.1e})".format(w, sign_p(w, 18)))
    res["pooled"] = pooled
    plot(figdata)
    for bb in BBS:
        for p in res[bb]["pairs"].values():
            for m in p.values():
                m.pop("dispersion_layer"), m.pop("drift_layer")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "routing_strength.json"), "w"), indent=1)
    open(os.path.join(OUT, "routing_strength.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


def plot(figdata):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "pdf.fonttype": 42})
    # Fig 1: per-layer token overlap with the pretrained router (mean over 35 runs, 95% CI)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
    for ax, bb in zip(axes, BBS):
        _, lay, _ = figdata[bb]
        for m in METHODS:
            x = lay[m]
            mu, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))
            ls = np.arange(1, len(mu) + 1)
            ax.plot(ls, mu, color=COLOR[m], lw=1.4, label=M_NAME[m])
            ax.fill_between(ls, mu - 1.96 * se, mu + 1.96 * se, color=COLOR[m], alpha=0.2, lw=0)
        ax.set_title(BB_NAME[bb]); ax.set_xlabel("MoE layer"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("top-$K$ overlap $O$ with\npretrained router")
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(PAPER, "fig_routing_layer_overlap.pdf")); plt.close(fig)

    # Fig 2: drift per fine-tune -> eval pair (seed mean), grouped bars
    short = {"arc_easy": "ARC-E", "arc_challenge": "ARC-C", "boolq": "BoolQ", "race_high": "RACE-H",
             "race_middle": "RACE-M", "math": "MATH", "gsm8k": "GSM8K", "openbookqa": "OBQA"}
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.8))
    for ax, bb in zip(axes, BBS):
        pm, _, _ = figdata[bb]
        names = list(pm)
        x = np.arange(len(names))
        for k, m in enumerate(METHODS):
            ax.bar(x + (k - 1) * 0.27, [pm[p][m]["drift"] for p in names], 0.27, color=COLOR[m], label=M_NAME[m])
        ax.set_xticks(x)
        ax.set_xticklabels(["{}\n$\\to${}".format(short[p.split("->")[0]], short[p.split("->")[1]]) for p in names], fontsize=7)
        ax.axhline(0, color="k", lw=0.5); ax.grid(alpha=0.3, axis="y")
        ax.set_ylabel("drift $D$"); ax.set_title(BB_NAME[bb])
    axes[0].legend(frameon=False, ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(PAPER, "fig_routing_pair_drift.pdf")); plt.close(fig)

    # Fig 3: per-layer drift and dispersion averaged over pairs
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2), sharex="col")
    for j, bb in enumerate(BBS):
        pm, _, _ = figdata[bb]
        for i, key in enumerate(("drift_layer", "dispersion_layer")):
            ax = axes[i, j]
            for m in METHODS:
                x = np.stack([r[m][key] for r in pm.values()])
                ax.plot(np.arange(1, x.shape[1] + 1), x.mean(0), color=COLOR[m], lw=1.4, label=M_NAME[m])
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(BB_NAME[bb])
            else:
                ax.set_xlabel("MoE layer")
    axes[0, 0].set_ylabel("drift $D$"); axes[1, 0].set_ylabel("seed dispersion $V$")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(PAPER, "fig_routing_layer_drift.pdf")); plt.close(fig)


if __name__ == "__main__":
    main()
