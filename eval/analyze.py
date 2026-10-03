"""Aggregate result JSONs of one stage into tables and paired statistics.

Reads  eval/results/<stage>/<backbone>/<split>/<eval>/*.json  and  eval/results/base/...
Writes eval/analysis/<stage>/
  cells.csv            one row per (backbone, split, ft->eval, method, config): mean/SD over seeds
  comparisons.csv      proposed vs ce / switch per pair: seed-mean difference, example-level
                       paired bootstrap CI and p, pair-level Wilcoxon, Holm-adjusted
  summary.md           human-readable tables
Methods are identified by (loss, config_id). With --selected, each loss is restricted
to its validation-selected configuration (analysis/<sel_stage>/selected_configs.json).

Usage:
  python analyze.py --stage smoke                       # all configs, all seeds
  python analyze.py --stage smoke --selected smoke --seeds 40,41,42 --proposed dipen_anchor
  python analyze.py --stage final --selected select --proposed dipen_anchor
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict

import fire
import numpy as np
from scipy import stats
from scipy.special import digamma, gammaln

from metrics import expected_calibration_error
from plots import plot_router_balance, plot_router_layerwise

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
METRICS = ("accuracy", "ece", "brier")
HIGHER = {"accuracy": True, "ece": False, "brier": False}
ROUTER_SCALAR_METRICS = (
    ("cv_mean", "usage CV", False),
    ("hard_load_cv_mean", "hard-load CV", False),
    ("entropy_norm_mean", "normalized entropy", True),
    ("kl_uniform_mean", "KL(usage || uniform)", False),
    ("kl_anchor_mean", "KL(usage || anchor prior)", False),
)


def dirichlet_kl_np(p, q, alpha):
    """KL[Dir(alpha p) || Dir(alpha q)] over the last axis.

    Numpy mirror of fine_tune/loss.py:dirichlet_kl, used here to score ANY run's
    observed eval-time usage against a target prior after the fact (not during
    training), so it must stay numerically consistent with the training-time
    formula: matched total concentration (both p and q sum to 1), no additive
    constant needed.
    """
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-8, None)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-8, None)
    a = float(alpha) * p
    b = float(alpha) * q
    sa = a.sum(-1)
    sb = b.sum(-1)
    return (
        gammaln(sa) - gammaln(sb)
        + (gammaln(b) - gammaln(a)).sum(-1)
        + ((a - b) * (digamma(a) - digamma(sa)[..., None])).sum(-1)
    )


def _load_anchor_prior(backbone, ft_dataset):
    """Load the cached empirical-Bayes prior m_l (dipen_anchor's target) for
    (backbone, ft_dataset), as a numpy [L, N] array, or None if it hasn't been
    computed for this pair yet (see fine_tune/train.py, PRIOR_DIR)."""
    paths = glob.glob(os.path.join(
        ROOT, "fine_tune", "runs", "priors", "{}_{}_*.pt".format(backbone, ft_dataset)
    ))
    if not paths:
        return None
    paths.sort(key=os.path.getmtime)
    try:
        import torch
    except ImportError:
        print("torch not available; skipping KL-to-anchor for {}/{}".format(backbone, ft_dataset))
        return None
    return torch.load(paths[-1], map_location="cpu").numpy()


def _load(stage):
    cells = []
    for p in glob.glob(os.path.join(RESULTS, stage, "*", "*", "*", "*.json")):
        with open(p) as f:
            cells.append(json.load(f))
    base = {}
    for p in glob.glob(os.path.join(RESULTS, "base", "*", "*", "*", "base.json")):
        with open(p) as f:
            r = json.load(f)
        base[(r["backbone"], r["split"], r["eval_dataset"])] = r
    return cells, base


def _metric_from_examples(per, idx, metric, n_bins=15):
    c = np.asarray(per["correct"])[idx]
    if metric == "accuracy":
        return float(c.mean())
    if metric == "brier":
        return float(np.asarray(per["brier"])[idx].mean())
    return expected_calibration_error(np.asarray(per["conf"])[idx], c, n_bins)


def paired_bootstrap(runs_a, runs_b, metric, n_boot=1000, seed=0):
    """Example-level paired bootstrap of (mean over seeds of metric A) - (same for B).

    runs_a/runs_b: lists of per_example dicts (one per seed) on the SAME examples.
    Returns (diff, ci_lo, ci_hi, two-sided p for sign 'A better than B')."""
    n = len(runs_a[0]["correct"])
    rng = np.random.default_rng(seed)
    full = np.arange(n)

    def stat(idx):
        a = np.mean([_metric_from_examples(r, idx, metric) for r in runs_a])
        b = np.mean([_metric_from_examples(r, idx, metric) for r in runs_b])
        return a - b

    d0 = stat(full)
    boots = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # p: fraction of bootstrap diffs on the other side of zero (two-sided)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(d0), float(lo), float(hi), float(min(1.0, max(p, 1.0 / n_boot)))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def main(stage="smoke", selected=None, seeds=None, proposed=None, split="test", n_boot=1000):
    with open(os.path.join(ROOT, "experiment_config.json")) as f:
        cfg = json.load(f)
    seeds = None if seeds is None else [int(s) for s in str(seeds).split(",")] if not isinstance(seeds, (list, tuple)) else [int(s) for s in seeds]
    sel = None
    if selected:
        with open(os.path.join(HERE, "analysis", selected, "selected_configs.json")) as f:
            sel = json.load(f)
    cells, base = _load(stage)
    odir = os.path.join(HERE, "analysis", stage + ("" if not selected else "_selected"))
    os.makedirs(odir, exist_ok=True)
    alpha = float(cfg["dipen"]["alpha"])

    # groups[(bb, split, ft, ev, loss, cid)] = {seed: result}
    groups = defaultdict(dict)
    for r in cells:
        if seeds is not None and r["seed"] not in seeds:
            continue
        if sel is not None:
            want = sel.get(r["backbone"], {}).get(r["fine_tune_dataset"], {}).get(r["condition"])
            if want is None or want["config_id"] != r["config_id"]:
                continue
        groups[(r["backbone"], r["split"], r["fine_tune_dataset"], r["eval_dataset"], r["condition"], r["config_id"])][r["seed"]] = r

    rows = []
    for key, by_seed in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        bb, sp, ft, ev, loss, cid = key
        row = {"backbone": bb, "split": sp, "ft": ft, "eval": ev, "method": loss, "config": cid,
               "n_seeds": len(by_seed), "seeds": sorted(by_seed)}
        for m in METRICS:
            v = np.array([r["metrics"][m] for r in by_seed.values()])
            row[m + "_mean"] = float(v.mean())
            row[m + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        rt = [r["router"] for r in by_seed.values() if r.get("router")]
        for k in ("cv_mean", "hard_load_cv_mean", "entropy_norm_mean"):
            row["router_" + k] = float(np.mean([x[k] for x in rt])) if rt else None
        rows.append(row)
    for (bb, sp, ev), r in sorted(base.items()):
        for ft, evs in cfg["pairing"].items():
            if ev in evs and any(x["ft"] == ft and x["eval"] == ev and x["split"] == sp and x["backbone"] == bb for x in rows):
                row = {"backbone": bb, "split": sp, "ft": ft, "eval": ev, "method": "base", "config": "-",
                       "n_seeds": 1, "seeds": []}
                for m in METRICS:
                    row[m + "_mean"] = r["metrics"][m]
                    row[m + "_sd"] = 0.0
                rt = r.get("router") or {}
                for k in ("cv_mean", "hard_load_cv_mean", "entropy_norm_mean"):
                    row["router_" + k] = rt.get(k)
                rows.append(row)

    with open(os.path.join(odir, "cells.csv"), "w", newline="") as f:
        cols = ["backbone", "split", "ft", "eval", "method", "config", "n_seeds"] + \
            [m + s for m in METRICS for s in ("_mean", "_sd")] + \
            ["router_cv_mean", "router_hard_load_cv_mean", "router_entropy_norm_mean"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # ---- router balance: multi-seed expert-utilization + KL-to-prior (test split only,
    # router stats are only collected on test targets) ----
    def _router_records(results, prior):
        recs = {"cv_mean": [], "hard_load_cv_mean": [], "entropy_norm_mean": [],
                "kl_uniform_mean": [], "kl_uniform_layer": [],
                "kl_anchor_mean": [], "kl_anchor_layer": []}
        for r in results:
            router = r.get("router")
            if not router:
                continue
            for k in ("cv_mean", "hard_load_cv_mean", "entropy_norm_mean"):
                if router.get(k) is not None:
                    recs[k].append(router[k])
            usage = router.get("usage_per_layer")
            if not usage:
                continue  # older cached result predates usage_per_layer; scalars above still usable
            usage = np.asarray(usage, dtype=np.float64)  # [L, N], each row sums to 1
            n = usage.shape[-1]
            uniform = np.full_like(usage, 1.0 / n)
            kl_u = dirichlet_kl_np(usage, uniform, alpha)
            recs["kl_uniform_layer"].append(kl_u.tolist())
            recs["kl_uniform_mean"].append(float(np.mean(kl_u)))
            if prior is not None and prior.shape == usage.shape:
                kl_a = dirichlet_kl_np(usage, prior, alpha)
                recs["kl_anchor_layer"].append(kl_a.tolist())
                recs["kl_anchor_mean"].append(float(np.mean(kl_a)))
        return recs

    prior_cache = {}

    def _prior(bb, ft):
        if (bb, ft) not in prior_cache:
            prior_cache[(bb, ft)] = _load_anchor_prior(bb, ft)
        return prior_cache[(bb, ft)]

    router_summary = {}
    test_pairs = set()
    for key, by_seed in groups.items():
        bb, sp, ft, ev, loss, cid = key
        if sp != "test":
            continue
        test_pairs.add((bb, ft, ev))
        recs = _router_records(by_seed.values(), _prior(bb, ft))
        if not any(recs.values()):
            continue
        gk = "{}|{}|{}".format(bb, ft, ev)
        router_summary.setdefault(gk, {"backbone": bb, "ft": ft, "eval": ev, "conditions": {}})
        router_summary[gk]["conditions"][loss] = {
            "n_seeds": len(by_seed), "seeds": sorted(by_seed), **recs,
        }
    for (bb, sp, ev), r in base.items():
        if sp != "test":
            continue
        for ft, evs in cfg["pairing"].items():
            if ev not in evs or (bb, ft, ev) not in test_pairs:
                continue
            recs = _router_records([r], _prior(bb, ft))
            if not any(recs.values()):
                continue
            gk = "{}|{}|{}".format(bb, ft, ev)
            router_summary.setdefault(gk, {"backbone": bb, "ft": ft, "eval": ev, "conditions": {}})
            router_summary[gk]["conditions"]["base"] = {"n_seeds": 1, "seeds": [], **recs}

    with open(os.path.join(odir, "router_summary.json"), "w") as f:
        json.dump(router_summary, f, indent=2)

    plot_dir = os.path.join(odir, "router_plots")
    if router_summary:
        os.makedirs(plot_dir, exist_ok=True)
    for gk, group in sorted(router_summary.items()):
        bb, ft, ev = group["backbone"], group["ft"], group["eval"]
        conds = group["conditions"]
        tag = "{}__{}-to-{}".format(bb, ft, ev)
        for metric_key, metric_label, higher_better in ROUTER_SCALAR_METRICS:
            values = {c: d.get(metric_key, []) for c, d in conds.items()}
            if not any(values.values()):
                continue
            plot_router_balance(
                values, "{}: {} → {} ({})".format(bb, ft, ev, metric_label),
                os.path.join(plot_dir, "{}__{}.png".format(tag, metric_key)),
                metric_label=metric_label, higher_is_better=higher_better,
            )
        for layer_key, metric_label in (
            ("kl_uniform_layer", "KL(usage ‖ uniform)"),
            ("kl_anchor_layer", "KL(usage ‖ anchor prior)"),
        ):
            layer_values = {c: d.get(layer_key, []) for c, d in conds.items()}
            if not any(layer_values.values()):
                continue
            plot_router_layerwise(
                layer_values, "{}: {} → {} per layer".format(bb, ft, ev),
                os.path.join(plot_dir, "{}__{}.png".format(tag, layer_key)),
                metric_label=metric_label,
            )

    # ---- comparisons (only meaningful with one config per method) ----
    comp_rows = []
    if proposed:
        by_method = defaultdict(dict)
        for key, by_seed in groups.items():
            bb, sp, ft, ev, loss, cid = key
            if sp != split:
                continue
            by_method[(bb, ft, ev)][loss] = by_seed
        for (bb, ft, ev), meth in sorted(by_method.items()):
            if proposed not in meth:
                continue
            for ref in ("ce", "switch"):
                if ref not in meth:
                    continue
                common = sorted(set(meth[proposed]) & set(meth[ref]))
                if not common:
                    continue
                ra = [meth[proposed][s]["per_example"] for s in common]
                rb = [meth[ref][s]["per_example"] for s in common]
                for m in METRICS:
                    d, lo, hi, p = paired_bootstrap(ra, rb, m, n_boot=n_boot)
                    better = d > 0 if HIGHER[m] else d < 0
                    comp_rows.append({"backbone": bb, "ft": ft, "eval": ev, "comparison": "{}-{}".format(proposed, ref),
                                      "metric": m, "n_seeds": len(common), "diff": d, "ci_lo": lo, "ci_hi": hi,
                                      "p_boot": p, "proposed_better": bool(better)})
        if comp_rows:
            adj = holm(np.array([c["p_boot"] for c in comp_rows]))
            for c, a in zip(comp_rows, adj):
                c["p_boot_holm"] = float(a)
        # pair-level Wilcoxon over (ft->eval) pairs, per backbone/comparison/metric
        pair_rows = []
        keys = set((c["backbone"], c["comparison"], c["metric"]) for c in comp_rows)
        for bb, cmpn, m in sorted(keys):
            diffs = [c["diff"] for c in comp_rows if (c["backbone"], c["comparison"], c["metric"]) == (bb, cmpn, m)]
            if len(diffs) >= 5 and any(x != 0 for x in diffs):
                p = float(stats.wilcoxon(diffs).pvalue)
            else:
                p = float("nan")
            wins = sum(1 for x in diffs if (x > 0 if HIGHER[m] else x < 0))
            pair_rows.append({"backbone": bb, "comparison": cmpn, "metric": m, "n_pairs": len(diffs),
                              "proposed_wins": wins, "mean_diff": float(np.mean(diffs)), "wilcoxon_p": p})
        valid = [r for r in pair_rows if not np.isnan(r["wilcoxon_p"])]
        if valid:
            adj = holm(np.array([r["wilcoxon_p"] for r in valid]))
            for r, a in zip(valid, adj):
                r["wilcoxon_p_holm"] = float(a)
        with open(os.path.join(odir, "comparisons.csv"), "w", newline="") as f:
            if comp_rows:
                w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
                w.writeheader()
                w.writerows(comp_rows)
        with open(os.path.join(odir, "pair_level.json"), "w") as f:
            json.dump(pair_rows, f, indent=2)

    # ---- markdown ----
    lines = ["# {} analysis ({})".format(stage, "selected configs" if sel else "all configs"), ""]
    for sp in ("val", "test"):
        sub = [r for r in rows if r["split"] == sp]
        if not sub:
            continue
        lines += ["## {} split".format(sp), "",
                  "| backbone | ft -> eval | method | config | seeds | acc | ECE | Brier | usage CV | entropy |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(sub, key=lambda r: (r["backbone"], r["ft"], r["eval"], r["method"] != "base", r["method"], r["config"])):
            def f(m):
                return "{:.4f} ± {:.4f}".format(r[m + "_mean"], r[m + "_sd"]) if r["n_seeds"] > 1 else "{:.4f}".format(r[m + "_mean"])
            cv = r.get("router_cv_mean")
            en = r.get("router_entropy_norm_mean")
            lines.append("| {} | {} -> {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r["backbone"], r["ft"], r["eval"], r["method"], r["config"], r["n_seeds"], f("accuracy"), f("ece"), f("brier"),
                "-" if cv is None else "{:.3f}".format(cv), "-" if en is None else "{:.3f}".format(en)))
        lines.append("")
    if comp_rows:
        lines += ["## Paired comparisons ({} split, example-level bootstrap over seed means)".format(split), "",
                  "| backbone | ft -> eval | comparison | metric | diff | 95% CI | p | p Holm |", "|---|---|---|---|---|---|---|---|"]
        for c in comp_rows:
            lines.append("| {} | {} -> {} | {} | {} | {:+.4f} | [{:+.4f}, {:+.4f}] | {:.3f} | {:.3f} |".format(
                c["backbone"], c["ft"], c["eval"], c["comparison"], c["metric"], c["diff"], c["ci_lo"], c["ci_hi"],
                c["p_boot"], c.get("p_boot_holm", float("nan"))))
    with open(os.path.join(odir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    fire.Fire(main)
