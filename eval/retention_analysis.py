"""Analysis of the final runs for the routing-preservation claims (CPU only).

  1. Equivalence of test accuracy (Di-Pen vs CE / Switch): per fine-tune -> eval pair, the
     seed-averaged per-example correctness of both methods is resampled over items (paired
     bootstrap); Di-Pen is equivalent within +-MARGIN when the 90% interval (TOST at 5%) lies
     inside [-MARGIN, +MARGIN].
  2. Forgetting: accuracy / ECE / Brier on MMLU, HellaSwag, WinoGrande for every final run and
     the base model; per method the mean change from base, and paired comparisons of Di-Pen
     with CE and Switch over the 35 (fine-tune dataset, seed) runs (Wilcoxon signed-rank).
  3. Routing preservation: per-token top-K overlap and top-1 agreement with the pretrained
     router (task test prompts and MMLU prompts), drift of expert usage from the
     empirical-Bayes prior above the base model, and seed-to-seed dispersion of usage.
  4. Within-pair Spearman correlations between routing preservation and forgetting.

Writes eval/analysis/final/retention_summary.{json,md}.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

from analyze import _load_anchor_prior, dirichlet_kl_np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "analysis", "final")
METHODS = ("ce", "switch", "dipen_anchor")
BENCH = ("mmlu", "hellaswag", "winogrande")
MARGIN = 0.01
ALPHA = 70.0
rng = np.random.default_rng(2026)


def _load(pattern):
    return [json.load(open(p)) for p in glob.glob(pattern)]


def equivalence(bb):
    cells = defaultdict(dict)  # (ft, ev) -> method -> [seeds x items] correctness
    for r in _load(os.path.join(RES, "final", bb, "test", "*", "*.json")):
        cells[(r["fine_tune_dataset"], r["eval_dataset"])].setdefault(r["condition"], {})[r["seed"]] = \
            np.asarray(r["per_example"]["correct"], dtype=float)
    out = []
    for (ft, ev), m in sorted(cells.items()):
        if not all(k in m for k in METHODS):
            continue
        mean = {k: np.mean([m[k][s] for s in sorted(m[k])], axis=0) for k in METHODS}
        n = len(mean["dipen_anchor"])
        idx = rng.integers(0, n, size=(2000, n))
        for ref in ("ce", "switch"):
            d = mean["dipen_anchor"] - mean[ref]
            boot = d[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [5, 95])
            out.append({"ft": ft, "eval": ev, "ref": ref, "diff": float(d.mean()), "ci90": [float(lo), float(hi)],
                        "equivalent": bool(lo > -MARGIN and hi < MARGIN), "n_items": n})
    return out


def forgetting(bb):
    base = {b: _load(os.path.join(RES, "retention", "base", bb, b, "base.json"))[0]["metrics"] for b in BENCH}
    runs = defaultdict(dict)  # (method, ft, seed) -> bench -> metrics
    for b in BENCH:
        for r in _load(os.path.join(RES, "retention", "final", bb, b, "*.json")):
            runs[(r["condition"], r["fine_tune_dataset"], r["seed"])][b] = r["metrics"]
    summary = {"base": base, "methods": {}, "paired": {}}
    for m in METHODS:
        keys = [k for k in runs if k[0] == m]
        summary["methods"][m] = {b: {met: {"mean": float(np.mean([runs[k][b][met] for k in keys])),
                                           "sd": float(np.std([runs[k][b][met] for k in keys], ddof=1)),
                                           "delta_vs_base": float(np.mean([runs[k][b][met] for k in keys]) - base[b][met])}
                                     for met in ("accuracy", "ece", "brier")} for b in BENCH}
        summary["methods"][m]["n_runs"] = len(keys)
        summary["methods"][m]["mean_accuracy_3bench"] = float(np.mean([np.mean([runs[k][b]["accuracy"] for b in BENCH]) for k in keys]))
    for ref in ("ce", "switch"):
        res = {}
        for b in list(BENCH) + ["mean3"]:
            for met in ("accuracy", "ece", "brier"):
                d = []
                for (m, ft, s) in runs:
                    if m != "dipen_anchor" or (ref, ft, s) not in runs:
                        continue
                    if b == "mean3":
                        d.append(np.mean([runs[(m, ft, s)][x][met] - runs[(ref, ft, s)][x][met] for x in BENCH]))
                    else:
                        d.append(runs[(m, ft, s)][b][met] - runs[(ref, ft, s)][b][met])
                d = np.asarray(d)
                better = (d > 0) if met == "accuracy" else (d < 0)
                p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else float("nan")
                res["{}_{}".format(b, met)] = {"mean_diff": float(d.mean()), "wins": int(better.sum()), "n": len(d), "wilcoxon_p": p}
        summary["paired"]["dipen_anchor-" + ref] = res
    return summary, runs


def routing(bb):
    ov = defaultdict(dict)
    for r in _load(os.path.join(RES, "retention", "final", bb, "overlap", "*.json")):
        ov[(r["condition"], r["fine_tune_dataset"], r["seed"])] = r["targets"]
    summ = {}
    for m in METHODS:
        task, mmlu, t1 = [], [], []
        for (c, ft, s), t in ov.items():
            if c != m:
                continue
            task.append(np.mean([v["overlap_mean"] for k, v in t.items() if k != "mmlu:retention"]))
            t1.append(np.mean([v["top1_mean"] for k, v in t.items() if k != "mmlu:retention"]))
            mmlu.append(t["mmlu:retention"]["overlap_mean"])
        summ[m] = {"overlap_task": float(np.mean(task)), "top1_task": float(np.mean(t1)), "overlap_mmlu": float(np.mean(mmlu)), "n": len(task)}
    paired = {}
    for ref in ("ce", "switch"):
        for key, fn in (("overlap_task", lambda t: np.mean([v["overlap_mean"] for k, v in t.items() if k != "mmlu:retention"])),
                        ("overlap_mmlu", lambda t: t["mmlu:retention"]["overlap_mean"])):
            d = np.asarray([fn(ov[("dipen_anchor", ft, s)]) - fn(ov[(ref, ft, s)])
                            for (c, ft, s) in ov if c == "dipen_anchor" and (ref, ft, s) in ov])
            paired["dipen_anchor-{}_{}".format(ref, key)] = {"mean_diff": float(d.mean()), "wins": int((d > 0).sum()), "n": len(d),
                                                             "wilcoxon_p": float(stats.wilcoxon(d).pvalue)}
    # drift above base and seed dispersion of dataset-level usage (test targets)
    usage = defaultdict(dict)
    for r in _load(os.path.join(RES, "final", bb, "test", "*", "*.json")):
        u = (r.get("router") or {}).get("usage_per_layer")
        if u:
            usage[(r["fine_tune_dataset"], r["eval_dataset"], r["condition"])][r["seed"]] = np.asarray(u)
    base_u = {}
    for r in _load(os.path.join(RES, "base", bb, "test", "*", "base.json")):
        u = (r.get("router") or {}).get("usage_per_layer")
        if u:
            base_u[r["eval_dataset"]] = np.asarray(u)
    drift, disp = defaultdict(list), defaultdict(list)
    for (ft, ev, m), by in usage.items():
        if m not in METHODS:
            continue
        prior = np.asarray(_load_anchor_prior(bb, ft), dtype=np.float64)
        kl = [np.mean(dirichlet_kl_np(u, prior, ALPHA)) for u in by.values()]
        if ev in base_u:
            drift[m].append(np.mean(kl) - np.mean(dirichlet_kl_np(base_u[ev], prior, ALPHA)))
        U = np.stack(list(by.values()))
        mu = U.mean(0)
        disp[m].append(np.mean([np.mean(dirichlet_kl_np(u, mu, ALPHA)) for u in U]))
    for m in METHODS:
        summ[m]["kl_drift_above_base"] = float(np.mean(drift[m])) if drift[m] else None
        summ[m]["seed_dispersion"] = float(np.mean(disp[m])) if disp[m] else None
        summ[m]["n_pairs"] = len(disp[m])
    return summ, paired, ov


def correlation(runs, ov):
    xs, ys, grp = [], [], []
    for (m, ft, s), t in ov.items():
        if (m, ft, s) in runs and m in METHODS:
            xs.append(t["mmlu:retention"]["overlap_mean"])
            ys.append(np.mean([runs[(m, ft, s)][b]["accuracy"] for b in BENCH]))
            grp.append(ft)
    xs, ys, grp = map(np.asarray, (xs, ys, grp))
    for g in set(grp):
        xs[grp == g] -= xs[grp == g].mean()
        ys[grp == g] -= ys[grp == g].mean()
    rho, p = stats.spearmanr(xs, ys)
    return {"spearman_rho": float(rho), "p": float(p), "n": len(xs),
            "what": "within fine-tune dataset: MMLU-prompt routing overlap vs mean retention accuracy"}


def main():
    out = {}
    for bb in ("qwen", "deepseekmoe"):
        eq = equivalence(bb)
        fg, runs = forgetting(bb)
        rt, rp, ov = routing(bb)
        out[bb] = {"equivalence": eq, "forgetting": fg, "routing": rt, "routing_paired": rp,
                   "correlation_overlap_retention": correlation(runs, ov)}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "retention_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    L = []
    for bb, o in out.items():
        L += ["## " + bb, ""]
        L.append("Equivalence (+-{:.0f} pp, 90% paired bootstrap): vs CE {}/9, vs Switch {}/9".format(
            MARGIN * 100, sum(e["equivalent"] for e in o["equivalence"] if e["ref"] == "ce"),
            sum(e["equivalent"] for e in o["equivalence"] if e["ref"] == "switch")))
        for e in o["equivalence"]:
            L.append("  {} -> {} vs {}: {:+.2f} pp [{:+.2f}, {:+.2f}] {}".format(
                e["ft"], e["eval"], e["ref"], 100 * e["diff"], 100 * e["ci90"][0], 100 * e["ci90"][1], "EQ" if e["equivalent"] else ""))
        L += ["", "Forgetting (accuracy; change vs base in parentheses):"]
        for b in BENCH:
            L.append("  {:<10} base {:.3f} | ".format(b, o["forgetting"]["base"][b]["accuracy"]) + " | ".join(
                "{} {:.3f} ({:+.3f}) ece {:.3f}".format(m, o["forgetting"]["methods"][m][b]["accuracy"]["mean"],
                                                         o["forgetting"]["methods"][m][b]["accuracy"]["delta_vs_base"],
                                                         o["forgetting"]["methods"][m][b]["ece"]["mean"]) for m in METHODS))
        for cmp_, r in o["forgetting"]["paired"].items():
            L.append("  {} mean3: acc {:+.4f} (wins {}/{}, p={:.3f}) ece {:+.4f} (wins {}/{}, p={:.3f})".format(
                cmp_, r["mean3_accuracy"]["mean_diff"], r["mean3_accuracy"]["wins"], r["mean3_accuracy"]["n"], r["mean3_accuracy"]["wilcoxon_p"],
                r["mean3_ece"]["mean_diff"], r["mean3_ece"]["wins"], r["mean3_ece"]["n"], r["mean3_ece"]["wilcoxon_p"]))
        L += ["", "Routing:"]
        for m in METHODS:
            r = o["routing"][m]
            L.append("  {:<13} overlap task {:.4f} top1 {:.4f} mmlu {:.4f} | drift {:.3f} | seed disp {:.4f}".format(
                m, r["overlap_task"], r["top1_task"], r["overlap_mmlu"], r["kl_drift_above_base"] or float("nan"), r["seed_dispersion"] or float("nan")))
        for k, r in o["routing_paired"].items():
            L.append("  {}: {:+.4f} (wins {}/{}, p={:.2g})".format(k, r["mean_diff"], r["wins"], r["n"], r["wilcoxon_p"]))
        c = o["correlation_overlap_retention"]
        L += ["  corr: {} rho={:+.3f} p={:.3f} n={}".format(c["what"], c["spearman_rho"], c["p"], c["n"]), ""]
    with open(os.path.join(OUT, "retention_summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
