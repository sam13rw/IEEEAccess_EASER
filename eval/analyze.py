"""Aggregate all per-cell result JSONs into tables, statistical tests, and heatmaps.

Reads:  eval/results/{backbone}/{eval_dataset}/*.json   (written by eval_cell.py)
Writes: eval/analysis/
          summary_metrics.csv      mean/sd across seeds for every cell
          significance_tests.csv   proposed-vs-CE paired test per (backbone,eval,ft)
          pairwise_statistics.csv  all strict seed-paired condition comparisons
          sign_test.json           proposed-vs-CE sign test across the 9 pairs
          heatmaps/<backbone>_<eval>_<metric>.png
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np

from plots import plot_router_heatmap
from stats import aggregate_seeds, paired_test, sign_test

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(os.path.dirname(HERE), "experiment_config.json")
RESULTS_ROOT = os.path.join(HERE, "results")
ANALYSIS_ROOT = os.path.join(HERE, "analysis")

METRICS = ["accuracy", "ece", "brier"]
HIGHER_IS_BETTER = {"accuracy": True, "ece": False, "brier": False}


def _mean_layer_arrays(arrays: List[List[float]]) -> List[float]:
    arrays = [a for a in arrays if a]
    if not arrays:
        return []
    min_len = min(len(a) for a in arrays)
    trimmed = np.array([a[:min_len] for a in arrays], dtype=float)
    return list(np.nanmean(trimmed, axis=0))


def load_all_cells():
    """Return list of parsed cell dicts."""
    cells = []
    for path in glob.glob(os.path.join(RESULTS_ROOT, "*", "*", "*.json")):
        try:
            with open(path) as f:
                cells.append(json.load(f))
        except Exception as e:  # noqa: BLE001
            print("Skip unreadable {}: {}".format(path, e))
    return cells


def main():
    with open(DEFAULT_CONFIG) as f:
        cfg = json.load(f)
    os.makedirs(ANALYSIS_ROOT, exist_ok=True)
    heatmap_dir = os.path.join(ANALYSIS_ROOT, "heatmaps")
    os.makedirs(heatmap_dir, exist_ok=True)

    cells = load_all_cells()
    if not cells:
        print("No result JSONs found under {}. Run eval_cell.py first.".format(RESULTS_ROOT))
        return

    # index: point[(backbone, eval, condition, ft)][metric][seed] = value
    point = defaultdict(lambda: defaultdict(dict))
    # router_layers[(backbone, eval, condition, ft)][metric] = list of per-seed per-layer arrays
    router_layers = defaultdict(lambda: defaultdict(list))

    for c in cells:
        key = (c["backbone"], c["eval_dataset"], c["condition"], c.get("fine_tune_dataset"))
        seed = c.get("seed")
        seed_key = "base" if seed is None else seed
        for m in METRICS:
            val = c.get("metrics", {}).get(m)
            if val is not None:
                point[key][m][seed_key] = val
        r = c.get("router", {})
        router_layers[key]["entropy_norm"].append(r.get("entropy_norm_per_layer", []))
        router_layers[key]["cv"].append(r.get("cv_per_layer", []))
        router_layers[key]["hard_load_cv"].append(
            r.get("hard_load_cv_per_layer", [])
        )
        router_layers[key]["unused_expert_fraction"].append(
            r.get("unused_expert_fraction_per_layer", [])
        )
        router_layers[key]["max_to_mean_load"].append(
            r.get("max_to_mean_load_per_layer", [])
        )

    # ---- summary_metrics.csv ----
    summary_path = os.path.join(ANALYSIS_ROOT, "summary_metrics.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backbone", "eval_dataset", "condition", "fine_tune_dataset", "metric", "mean", "std", "n_seeds"])
        for key in sorted(point.keys(), key=lambda k: tuple(str(x) for x in k)):
            backbone, eval_ds, condition, ft = key
            for m in METRICS:
                vals = list(point[key][m].values())
                agg = aggregate_seeds(vals)
                w.writerow([backbone, eval_ds, condition, ft, m,
                            "{:.5f}".format(agg["mean"]), "{:.5f}".format(agg["std"]), agg["n"]])
    print("Wrote {}".format(summary_path))

    # ---- significance_tests.csv (proposed vs ce, per backbone/eval/ft) ----
    sig_path = os.path.join(ANALYSIS_ROOT, "significance_tests.csv")
    sign_inputs = defaultdict(lambda: defaultdict(list))  # [(backbone, metric)] -> list of mean improvements per pair
    with open(sig_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backbone", "eval_dataset", "fine_tune_dataset", "metric", "test",
                    "mean_ce", "mean_proposed", "p_value", "effect_size", "n_pairs"])
        combos = set((k[0], k[1], k[3]) for k in point.keys() if k[2] in ("ce", "proposed"))
        for backbone, eval_ds, ft in sorted(combos, key=lambda t: tuple(str(x) for x in t)):
            for m in METRICS:
                ce_d = point[(backbone, eval_ds, "ce", ft)][m]
                pr_d = point[(backbone, eval_ds, "proposed", ft)][m]
                seeds = sorted(set(ce_d.keys()) & set(pr_d.keys()))
                if not seeds:
                    continue
                ce_vals = [ce_d[s] for s in seeds]
                pr_vals = [pr_d[s] for s in seeds]
                res = paired_test(pr_vals, ce_vals, higher_is_better=HIGHER_IS_BETTER[m])
                w.writerow([backbone, eval_ds, ft, m, res["test"],
                            "{:.5f}".format(res["mean_ce"]), "{:.5f}".format(res["mean_proposed"]),
                            "{:.5g}".format(res["p_value"]), "{:.4f}".format(res["effect_size"]), len(seeds)])
                improvement = (res["mean_proposed"] - res["mean_ce"]) if HIGHER_IS_BETTER[m] \
                    else (res["mean_ce"] - res["mean_proposed"])
                sign_inputs[(backbone, m)][ft + "->" + eval_ds] = improvement
    print("Wrote {}".format(sig_path))

    # ---- pairwise_statistics.csv (strict matched-seed comparisons) ----
    pairwise_path = os.path.join(ANALYSIS_ROOT, "pairwise_statistics.csv")
    comparisons = [
        ("switch", "ce"),
        ("proposed", "ce"),
        ("proposed", "switch"),
    ]
    with open(pairwise_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "backbone", "eval_dataset", "fine_tune_dataset", "metric",
            "comparator", "reference", "test", "mean_comparator",
            "mean_reference", "p_value", "effect_size", "n_pairs",
        ])
        combos = set(
            (k[0], k[1], k[3])
            for k in point.keys()
            if k[2] in ("ce", "switch", "proposed") and k[3] is not None
        )
        for backbone, eval_ds, ft in sorted(
            combos, key=lambda t: tuple(str(x) for x in t)
        ):
            for comparator, reference in comparisons:
                for m in METRICS:
                    comparator_d = point[
                        (backbone, eval_ds, comparator, ft)
                    ][m]
                    reference_d = point[
                        (backbone, eval_ds, reference, ft)
                    ][m]
                    seeds = sorted(
                        set(comparator_d.keys()) & set(reference_d.keys())
                    )
                    if not seeds:
                        continue
                    comparator_vals = [comparator_d[s] for s in seeds]
                    reference_vals = [reference_d[s] for s in seeds]
                    res = paired_test(
                        comparator_vals,
                        reference_vals,
                        higher_is_better=HIGHER_IS_BETTER[m],
                    )
                    w.writerow([
                        backbone, eval_ds, ft, m, comparator, reference,
                        res["test"],
                        "{:.5f}".format(res["mean_proposed"]),
                        "{:.5f}".format(res["mean_ce"]),
                        "{:.5g}".format(res["p_value"]),
                        "{:.4f}".format(res["effect_size"]),
                        len(seeds),
                    ])
    print("Wrote {}".format(pairwise_path))

    # ---- sign_test.json (across the (fine-tune, eval) pairs) ----
    sign_out = {}
    for (backbone, m), pairmap in sign_inputs.items():
        sign_out.setdefault(backbone, {})[m] = {
            "result": sign_test(list(pairmap.values())),
            "per_pair_improvement": pairmap,
        }
    sign_path = os.path.join(ANALYSIS_ROOT, "sign_test.json")
    with open(sign_path, "w") as f:
        json.dump(sign_out, f, indent=2)
    print("Wrote {}".format(sign_path))

    # ---- router heatmaps (per backbone, per eval_dataset; separate grids) ----
    be_pairs = set((k[0], k[1]) for k in router_layers.keys())
    for backbone, eval_ds in sorted(be_pairs):
        for metric_name, metric_label in [
            ("entropy_norm", "normalized entropy"),
            ("cv", "soft expert-usage CV"),
            ("hard_load_cv", "hard top-k load CV"),
            ("unused_expert_fraction", "unused expert fraction"),
            ("max_to_mean_load", "maximum / mean hard load"),
        ]:
            col_labels, columns = [], []
            # base column
            base_key = (backbone, eval_ds, "base", None)
            if base_key in router_layers:
                arr = _mean_layer_arrays(router_layers[base_key][metric_name])
                if arr:
                    col_labels.append("base")
                    columns.append(arr)
            # fine-tuned columns
            fts = sorted(set(k[3] for k in router_layers if k[0] == backbone and k[1] == eval_ds and k[2] in ("ce", "switch", "proposed") and k[3]))
            for ft in fts:
                for cond in ("ce", "switch", "proposed"):
                    key = (backbone, eval_ds, cond, ft)
                    if key in router_layers:
                        arr = _mean_layer_arrays(router_layers[key][metric_name])
                        if arr:
                            col_labels.append("{}/{}".format(ft, cond))
                            columns.append(arr)
            if not columns:
                continue
            min_len = min(len(c) for c in columns)
            matrix = [[columns[j][i] for j in range(len(columns))] for i in range(min_len)]
            out_path = os.path.join(heatmap_dir, "{}_{}_{}.png".format(backbone, eval_ds, metric_name))
            plot_router_heatmap(
                matrix, col_labels,
                title="{} | {} | {}".format(backbone, eval_ds, metric_label),
                out_path=out_path, metric_label=metric_label,
            )

    print("\nAnalysis complete. See {}".format(ANALYSIS_ROOT))


if __name__ == "__main__":
    main()
