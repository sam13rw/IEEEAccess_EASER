"""Hierarchical (clustered) resampling statistics for the final runs (round-2 review, R2-7). CPU.

The earlier equivalence test averaged the seeds before resampling items, so training-seed
variability did not enter its interval. Here every interval resamples the levels of the design:

  pair level (one backbone, one fine-tune -> eval pair):
      seeds (with replacement, matched across methods: a seed fixes the data order and the
      initialisation of every method) x test items (with replacement, paired across methods).
  backbone level (mean over the pairs of one backbone):
      fine-tune datasets as clusters (pairs that share a fine-tune dataset share its runs), then
      seeds, then items. Backbones are never pooled.

Effect sizes: accuracy and Brier differences in percentage points / absolute units; routing drift
as relative reduction (1 - D_method / D_ref); token overlap both as absolute difference and as the
relative reduction of CHANGED expert assignments, 1 - (1 - O_method) / (1 - O_ref).
Equivalence (TOST at 5%): 90% interval inside +-margin; the margin is reported next to the seed SD
of CE accuracy and the binomial standard error of a test set, which motivate it.

Writes eval/analysis/final/hier_stats.{json,md}.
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
ALPHA = 70.0
B = 10000  # raised from 2000 on 2026-11-23: a pair-level equivalence bound sat within Monte Carlo error of the margin
MARGIN = 0.01
DRIFT_MIN = 0.05
PROPOSED = "dipen_anchor"
REFS = ("ce", "switch", "kl_anchor", "l2_anchor", "l2sp_router", "distill", "frozen_router")
rng = np.random.default_rng(2026)


def load(bb):
    """cells[(ft, ev)][method][seed] = dict(correct, brier, usage)"""
    cells = defaultdict(lambda: defaultdict(dict))
    for p in glob.glob(os.path.join(RES, "final", bb, "test", "*", "*.json")):
        r = json.load(open(p))
        if r.get("seed") is None:
            continue
        cells[(r["fine_tune_dataset"], r["eval_dataset"])][r["condition"]][int(r["seed"])] = {
            "correct": np.asarray(r["per_example"]["correct"], float),
            "brier": np.asarray(r["per_example"]["brier"], float),
            "usage": np.asarray(r["router"]["usage_per_layer"], float)}
    base = {}
    for p in glob.glob(os.path.join(RES, "base", bb, "test", "*", "base.json")):
        r = json.load(open(p))
        base[r["eval_dataset"]] = np.asarray(r["router"]["usage_per_layer"], float)
    ov = defaultdict(dict)
    for p in glob.glob(os.path.join(RES, "retention", "final", bb, "overlap", "*.json")):
        r = json.load(open(p))
        for k, v in r["targets"].items():
            if k.endswith(":test"):
                ov[(r["fine_tune_dataset"], k.split(":")[0], r["condition"])][int(r["seed"])] = v["overlap_mean"]
    return cells, base, ov


def _boot_pair(dA, dB, seeds, B=B):
    """Item-level paired difference mean(A - B) resampling seeds then items. dA/dB: {seed: [n]}."""
    S = np.asarray(seeds)
    n = len(dA[S[0]])
    D = np.stack([dA[s] - dB[s] for s in S])          # [S, n]
    si = rng.integers(0, len(S), size=(B, len(S)))
    ii = rng.integers(0, n, size=(B, n))
    # mean over resampled seeds of the mean over resampled items
    item_means = D[:, ii].mean(-1)                    # [S, B]
    return D.mean(), item_means[si, np.arange(B)[:, None]].mean(1)


def pair_level(bb, cells, base, ov):
    rows = []
    for (ft, ev), by in sorted(cells.items()):
        if PROPOSED not in by:
            continue
        prior = np.asarray(_load_anchor_prior(bb, ft), float)
        b_kl = float(np.mean(dirichlet_kl_np(base[ev], prior, ALPHA)))
        for ref in REFS:
            if ref not in by:
                continue
            seeds = sorted(set(by[PROPOSED]) & set(by[ref]))
            if not seeds:
                continue
            row = {"ft": ft, "eval": ev, "ref": ref, "seeds": seeds}
            for key in ("correct", "brier"):
                est, boot = _boot_pair({s: by[PROPOSED][s][key] for s in seeds}, {s: by[ref][s][key] for s in seeds}, seeds)
                row[key] = {"diff": float(est), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                            "ci90": np.percentile(boot, [5, 95]).tolist()}
            lo, hi = row["correct"]["ci90"]
            row["equivalent_acc"] = bool(lo > -MARGIN and hi < MARGIN) if len(seeds) > 1 else None
            dP = np.array([np.mean(dirichlet_kl_np(by[PROPOSED][s]["usage"], prior, ALPHA)) - b_kl for s in seeds])
            dR = np.array([np.mean(dirichlet_kl_np(by[ref][s]["usage"], prior, ALPHA)) - b_kl for s in seeds])
            si = rng.integers(0, len(seeds), size=(B, len(seeds)))
            absd = dP[si].mean(1) - dR[si].mean(1)
            rel = 1 - dP[si].mean(1) / dR[si].mean(1)
            ok_rel = dR.mean() > DRIFT_MIN  # relative change is undefined when the reference barely drifts
            row["drift"] = {"proposed": float(dP.mean()), "ref": float(dR.mean()),
                            "abs_diff": float(dP.mean() - dR.mean()),
                            "abs_diff_ci95": np.percentile(absd, [2.5, 97.5]).tolist(),
                            "rel_reduction": float(1 - dP.mean() / dR.mean()) if ok_rel else None,
                            "rel_reduction_ci95": np.percentile(rel, [2.5, 97.5]).tolist() if ok_rel else None}
            oP, oR = ov.get((ft, ev, PROPOSED), {}), ov.get((ft, ev, ref), {})
            so = [s for s in seeds if s in oP and s in oR]
            if so:
                a, b = np.array([oP[s] for s in so]), np.array([oR[s] for s in so])
                si = rng.integers(0, len(so), size=(B, len(so)))
                chg = 1 - (1 - a[si].mean(1)) / (1 - b[si].mean(1))
                row["overlap"] = {"proposed": float(a.mean()), "ref": float(b.mean()), "diff": float((a - b).mean()),
                                  "changed_assignment_reduction": float(1 - (1 - a.mean()) / (1 - b.mean())),
                                  "changed_assignment_reduction_ci95": np.percentile(chg, [2.5, 97.5]).tolist()}
            rows.append(row)
    return rows


def backbone_level(bb, cells, ov):
    """Mean over pairs of the accuracy difference and of the overlap change reduction,
    clusters = fine-tune datasets, then seeds, then items."""
    out = {}
    for ref in REFS:
        pairs = [(ft, ev) for (ft, ev), by in cells.items() if PROPOSED in by and ref in by
                 and len(set(by[PROPOSED]) & set(by[ref])) >= 2]
        if not pairs:
            continue
        fts = sorted(set(ft for ft, _ in pairs))
        D = {}
        for ft, ev in pairs:
            by = cells[(ft, ev)]
            seeds = sorted(set(by[PROPOSED]) & set(by[ref]))
            D[(ft, ev)] = (seeds, np.stack([by[PROPOSED][s]["correct"] - by[ref][s]["correct"] for s in seeds]))
        boots = np.empty(B)
        for b in range(B):
            fsel = rng.choice(fts, size=len(fts), replace=True)
            vals = []
            for ft in fsel:
                for (f2, ev) in pairs:
                    if f2 != ft:
                        continue
                    seeds, M = D[(f2, ev)]
                    si = rng.integers(0, M.shape[0], size=M.shape[0])
                    ii = rng.integers(0, M.shape[1], size=M.shape[1])
                    vals.append(M[si][:, ii].mean())
            boots[b] = np.mean(vals)
        est = float(np.mean([M.mean() for _, M in D.values()]))
        out[ref] = {"acc_diff_mean_over_pairs": est, "ci95": np.percentile(boots, [2.5, 97.5]).tolist(),
                    "ci90": np.percentile(boots, [5, 95]).tolist(), "n_pairs": len(pairs), "n_clusters": len(fts)}
    return out


def js_np(p, q):
    p, q = np.clip(p, 1e-12, None), np.clip(q, 1e-12, None)
    m = 0.5 * (p + q)
    return 0.5 * (p * np.log(p / m)).sum(-1) + 0.5 * (q * np.log(q / m)).sum(-1)


def routing_backbone_level(bb, cells, base, ov):
    """Backbone-level routing effects with fine-tune datasets as clusters, then seeds:
    relative reduction of the drift D, of the Jensen-Shannon distance to the base usage (independent of
    the Dirichlet family), and of the share of changed top-K assignments (1 - overlap)."""
    out = {}
    for ref in REFS:
        units = {}  # (ft, ev) -> dict(seed -> (D_p, D_r, JS_p, JS_r, chg_p, chg_r))
        for (ft, ev), by in cells.items():
            if PROPOSED not in by or ref not in by or ev not in base:
                continue
            prior = np.asarray(_load_anchor_prior(bb, ft), float)
            bu = base[ev]
            b_kl = float(np.mean(dirichlet_kl_np(bu, prior, ALPHA)))
            seeds = sorted(set(by[PROPOSED]) & set(by[ref]))
            if len(seeds) < 2:
                continue
            u = {}
            for s in seeds:
                up, ur = by[PROPOSED][s]["usage"], by[ref][s]["usage"]
                op, orr = ov.get((ft, ev, PROPOSED), {}).get(s), ov.get((ft, ev, ref), {}).get(s)
                u[s] = (float(np.mean(dirichlet_kl_np(up, prior, ALPHA))) - b_kl, float(np.mean(dirichlet_kl_np(ur, prior, ALPHA))) - b_kl,
                        float(np.mean(js_np(up, bu))), float(np.mean(js_np(ur, bu))),
                        None if op is None else 1 - op, None if orr is None else 1 - orr)
            units[(ft, ev)] = u
        if not units:
            continue
        fts = sorted(set(ft for ft, _ in units))

        def stat(sample):
            # ratio of means over the sampled (pair, seed) cells: 1 - sum(prop)/sum(ref)
            res = {}
            for name, i in (("drift", 0), ("js", 2), ("changed", 4)):
                num = [v[i] for v in sample if v[i] is not None]
                den = [v[i + 1] for v in sample if v[i + 1] is not None]
                res[name] = float(1 - np.sum(num) / np.sum(den)) if num and den else None
            res["drift_lower_share"] = float(np.mean([v[0] < v[1] for v in sample]))
            return res

        full = stat([v for u in units.values() for v in u.values()])
        boots = []
        for _ in range(B):
            sample = []
            for ft in rng.choice(fts, size=len(fts), replace=True):
                for (f2, ev), u in units.items():
                    if f2 != ft:
                        continue
                    ss = list(u)
                    for s in rng.choice(ss, size=len(ss), replace=True):
                        sample.append(u[s])
            boots.append(stat(sample))
        res = {"n_pairs": len(units), "n_clusters": len(fts)}
        for k in ("drift", "js", "changed"):
            vals = [b[k] for b in boots if b[k] is not None]
            res[k] = {"reduction": full[k], "ci95": np.percentile(vals, [2.5, 97.5]).tolist() if vals else None}
        res["share_of_runs_with_lower_drift"] = full["drift_lower_share"]
        out[ref] = res
    return out


def margin_justification(bb, cells):
    sds, ses = [], []
    for (ft, ev), by in cells.items():
        if "ce" in by and len(by["ce"]) > 1:
            acc = [by["ce"][s]["correct"].mean() for s in by["ce"]]
            sds.append(np.std(acc, ddof=1))
            p = np.mean(acc)
            ses.append(np.sqrt(p * (1 - p) / len(next(iter(by["ce"].values()))["correct"])))
    return {"median_ce_seed_sd_pp": 100 * float(np.median(sds)), "median_binomial_se_pp": 100 * float(np.median(ses)),
            "margin_pp": 100 * MARGIN}


def main():
    out, md = {}, ["# Hierarchical resampling statistics (final runs)", ""]
    for bb in ("qwen", "deepseekmoe"):
        cells, base, ov = load(bb)
        rows = pair_level(bb, cells, base, ov)
        out[bb] = {"pairs": rows, "backbone": backbone_level(bb, cells, ov), "margin": margin_justification(bb, cells),
                   "routing_backbone": routing_backbone_level(bb, cells, base, ov)}
        m = out[bb]["margin"]
        md += ["## {}".format(bb), "",
               "Margin +-{:.1f} pp; median CE seed SD {:.2f} pp; median binomial SE of a test set {:.2f} pp.".format(
                   m["margin_pp"], m["median_ce_seed_sd_pp"], m["median_binomial_se_pp"]), "",
               "| pair | ref | seeds | acc diff pp [95% CI] | equiv | drift diff [95% CI] | drift red. | changed-assignment red. [95% CI] |",
               "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            c = r["correct"]
            ovs = r.get("overlap")
            dr = r["drift"]
            md.append("| {}->{} | {} | {} | {:+.2f} [{:+.2f}, {:+.2f}] | {} | {:+.3f} [{:+.3f}, {:+.3f}] | {} | {} |".format(
                r["ft"], r["eval"], r["ref"], len(r["seeds"]), 100 * c["diff"], 100 * c["ci95"][0], 100 * c["ci95"][1],
                {True: "yes", False: "no", None: "-"}[r["equivalent_acc"]], dr["abs_diff"], *dr["abs_diff_ci95"],
                "-" if dr["rel_reduction"] is None else "{:.0%} [{:.0%}, {:.0%}]".format(dr["rel_reduction"], *dr["rel_reduction_ci95"]),
                "-" if not ovs else "{:.0%} [{:.0%}, {:.0%}]".format(ovs["changed_assignment_reduction"],
                                                                     *ovs["changed_assignment_reduction_ci95"])))
        md += ["", "Backbone level (clusters = fine-tune datasets):", ""]
        for ref, v in out[bb]["backbone"].items():
            md.append("- vs {}: mean acc diff {:+.2f} pp, 95% CI [{:+.2f}, {:+.2f}], 90% CI [{:+.2f}, {:+.2f}] ({} pairs, {} clusters)".format(
                ref, 100 * v["acc_diff_mean_over_pairs"], 100 * v["ci95"][0], 100 * v["ci95"][1],
                100 * v["ci90"][0], 100 * v["ci90"][1], v["n_pairs"], v["n_clusters"]))
        md += ["", "Backbone-level routing effects (relative reductions of Di-Pen vs ref; clusters = fine-tune datasets, then seeds):", ""]
        for ref, v in out[bb]["routing_backbone"].items():
            f = lambda k: "-" if v[k]["reduction"] is None else "{:.0%} [{:.0%}, {:.0%}]".format(v[k]["reduction"], *v[k]["ci95"])  # noqa: E731
            md.append("- vs {}: drift {}, Jensen-Shannon {}, changed top-K assignments {}; runs with lower drift {:.0%} ({} pairs)".format(
                ref, f("drift"), f("js"), f("changed"), v["share_of_runs_with_lower_drift"], v["n_pairs"]))
        md.append("")
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "hier_stats.json"), "w"), indent=1)
    open(os.path.join(OUT, "hier_stats.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
