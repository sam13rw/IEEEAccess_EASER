"""Compact comparison of all fine-tuned methods (round-2 review, R2-4). CPU.

Per backbone and method, over the nine fine-tune -> eval test pairs and the final seeds:
  acc        mean test accuracy (%)
  dacc       accuracy difference to CE (pp) with a 95% interval that resamples fine-tune datasets as
             clusters and then seeds (matched runs only)
  drift      routing drift D (Dirichlet, alpha 70, relative to the base model)
  js         Jensen-Shannon divergence of the usage to the base usage (x 1e3), independent of D
  overlap    token top-K overlap with the pretrained router on the test prompts / MMLU prompts
Writes paper/generated/tab_baselines.tex and eval/analysis/final/baseline_table.{json,md}.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np

from analyze import _load_anchor_prior, dirichlet_kl_np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "analysis", "final")
GEN = os.path.join(os.path.dirname(HERE), "paper", "revision")
METHODS = [("ce", "CE"), ("switch", "Switch"), ("frozen_router", "Frozen router"), ("l2sp_router", "L2-SP"),
           ("distill", "Distillation"), ("l2_anchor", "L2 to prior"), ("kl_anchor", "KL to prior"),
           ("dipen_anchor", "Di-Pen")]
BB = (("qwen", "Qwen1.5-MoE"), ("deepseekmoe", "DeepSeekMoE"))
B = 2000
rng = np.random.default_rng(2026)


def js(p, q):
    p, q = np.clip(p, 1e-12, None), np.clip(q, 1e-12, None)
    m = 0.5 * (p + q)
    return 0.5 * (p * np.log(p / m)).sum(-1) + 0.5 * (q * np.log(q / m)).sum(-1)


def collect(bb):
    runs = defaultdict(dict)  # method -> (ft, ev, seed) -> metrics
    base = {}
    for p in glob.glob(os.path.join(RES, "base", bb, "test", "*", "base.json")):
        r = json.load(open(p))
        base[r["eval_dataset"]] = np.asarray(r["router"]["usage_per_layer"], float)
    ov = {}
    for p in glob.glob(os.path.join(RES, "retention", "final", bb, "overlap", "*.json")):
        r = json.load(open(p))
        for k, v in r["targets"].items():
            ov[(r["condition"], r["fine_tune_dataset"], k, int(r["seed"]))] = v["overlap_mean"]
    priors = {}
    for p in glob.glob(os.path.join(RES, "final", bb, "test", "*", "*.json")):
        r = json.load(open(p))
        m, ft, ev, s = r["condition"], r["fine_tune_dataset"], r["eval_dataset"], r.get("seed")
        if s is None or m not in dict(METHODS) or ev not in base:
            continue
        if ft not in priors:
            priors[ft] = np.asarray(_load_anchor_prior(bb, ft), float)
        u = np.asarray(r["router"]["usage_per_layer"], float)
        b = base[ev]
        runs[m][(ft, ev, int(s))] = {
            "acc": 100 * r["metrics"]["accuracy"],
            "drift": float(np.mean(dirichlet_kl_np(u, priors[ft], 70.0)) - np.mean(dirichlet_kl_np(b, priors[ft], 70.0))),
            "js": 1e3 * float(np.mean(js(u, b))),
            "ov": ov.get((m, ft, "{}:test".format(ev), int(s))),
            "ov_mmlu": ov.get((m, ft, "mmlu:retention", int(s)))}
    return runs


def dacc_ci(runs, m):
    keys = sorted(set(runs[m]) & set(runs["ce"]))
    if not keys:
        return None, None, 0
    by_ft = defaultdict(lambda: defaultdict(list))
    for ft, ev, s in keys:
        by_ft[ft][s].append(runs[m][(ft, ev, s)]["acc"] - runs["ce"][(ft, ev, s)]["acc"])
    fts = sorted(by_ft)
    est = float(np.mean([runs[m][k]["acc"] - runs["ce"][k]["acc"] for k in keys]))
    boots = []
    for _ in range(B):
        vals = []
        for ft in rng.choice(fts, size=len(fts), replace=True):
            seeds = list(by_ft[ft])
            for s in rng.choice(seeds, size=len(seeds), replace=True):
                vals.extend(by_ft[ft][s])
        boots.append(np.mean(vals))
    return est, np.percentile(boots, [2.5, 97.5]).tolist(), len(keys)


def main():
    out, md, tex = {}, ["# All fine-tuned methods (final stage)", ""], []
    for bb, name in BB:
        runs = collect(bb)
        out[bb] = {}
        md += ["## " + name, "", "| method | runs | acc | dacc vs CE [95% CI] | drift | JS x1e3 | overlap | overlap MMLU |",
               "|---|---|---|---|---|---|---|---|"]
        for k, (m, label) in enumerate(METHODS):
            if m not in runs:
                continue
            v = list(runs[m].values())
            mean = lambda key: (float(np.mean([x[key] for x in v if x[key] is not None])) if any(x[key] is not None for x in v) else None)  # noqa: E731
            est, ci, n = (None, None, 0) if m == "ce" else dacc_ci(runs, m)
            row = {"n_runs": len(v), "acc": mean("acc"), "dacc": est, "dacc_ci95": ci, "drift": mean("drift"),
                   "js": mean("js"), "overlap": mean("ov"), "overlap_mmlu": mean("ov_mmlu")}
            out[bb][m] = row
            fmt = lambda x, f: "-" if x is None else f.format(x)  # noqa: E731
            dtxt = "-" if est is None else "{:+.2f} [{:+.2f}, {:+.2f}]".format(est, *ci)
            md.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(label, len(v), fmt(row["acc"], "{:.2f}"), dtxt,
                      fmt(row["drift"], "{:.3f}"), fmt(row["js"], "{:.3f}"), fmt(row["overlap"], "{:.4f}"), fmt(row["overlap_mmlu"], "{:.4f}")))
            dtex = "--" if est is None else "${:+.2f}$ {{\\scriptsize$[{:+.2f},{:+.2f}]$}}".format(est, *ci)
            if k == 0:
                tex.append("\\multicolumn{{6}}{{l}}{{\\textit{{{}}}}}\\\\".format(name))
            tex.append("{} & {} & {} & {} & {} & {} \\\\".format(
                label, fmt(row["acc"], "{:.1f}"), dtex, fmt(row["drift"], "{:.2f}"),
                fmt(row["js"], "{:.2f}"), fmt(row["overlap_mmlu"] and 100 * row["overlap_mmlu"], "{:.1f}")))
        md.append("")
        tex.append("\\hline")
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(GEN, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "baseline_table.json"), "w"), indent=1)
    open(os.path.join(OUT, "baseline_table.md"), "w").write("\n".join(md))
    open(os.path.join(GEN, "tab_baselines.tex"), "w").write("% generated by eval/baseline_table.py\n" + "\n".join(tex[:-1]) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
