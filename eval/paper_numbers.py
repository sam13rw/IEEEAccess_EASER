"""Numbers for the revised paper that are not in analyze.py / retention_analysis.py outputs (CPU only).

  1. Test tables: accuracy (mean +- SD over seeds), ECE and Brier per backbone, pair and method.
  2. Expert-utilization statistics on the test sets, averaged over pairs and seeds.
  3. Compute cost of the final training runs (duration, peak memory) per backbone and method.
  4. Sensitivity of transfer-validation accuracy to the regularization weight (selection grid).
  5. Overlap sensitivity: test accuracy without the items flagged by eval/overlap_check.py.

Writes eval/analysis/final/paper_numbers.json and prints a readable summary.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "analysis", "final")
CFG = json.load(open(os.path.join(ROOT, "experiment_config.json")))
METHODS = ("ce", "switch", "dipen_anchor")
BBS = ("qwen", "deepseekmoe")


def pairs():
    return [(ft, ev) for ft in CFG["fine_tune_datasets"] for ev in CFG["pairing"][ft]]


def load_final(bb, split="test"):
    runs = defaultdict(dict)  # (ft, ev, method) -> seed -> json
    for p in glob.glob(os.path.join(RES, "final", bb, split, "*", "*.json")):
        r = json.load(open(p))
        if r["condition"] in METHODS:
            runs[(r["fine_tune_dataset"], r["eval_dataset"], r["condition"])][r["seed"]] = r
    base = {}
    for p in glob.glob(os.path.join(RES, "base", bb, split, "*", "base.json")):
        r = json.load(open(p))
        base[r["eval_dataset"]] = r
    return runs, base


def tables(bb, runs, base):
    out = {}
    for ft, ev in pairs():
        row = {"base": {k: base[ev]["metrics"][k] for k in ("accuracy", "ece", "brier")}}
        for m in METHODS:
            by = runs[(ft, ev, m)]
            row[m] = {k: float(np.mean([r["metrics"][k] for r in by.values()])) for k in ("accuracy", "ece", "brier")}
            row[m].update({k + "_sd": float(np.std([r["metrics"][k] for r in by.values()], ddof=1)) for k in ("accuracy", "ece", "brier")})
            row[m]["n"] = len(by)
        out["{}->{}".format(ft, ev)] = row
    return out


def utilization(bb, runs, base):
    keys = ("cv_mean", "hard_load_cv_mean", "entropy_norm_mean", "unused_expert_fraction_mean", "max_to_mean_load_mean")
    acc = defaultdict(lambda: defaultdict(list))
    for ft, ev in pairs():
        for m in METHODS:
            for r in runs[(ft, ev, m)].values():
                for k in keys:
                    acc[m][k].append(r["router"][k])
        for k in keys:
            acc["base"][k].append(base[ev]["router"][k])
    return {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in acc.items()}


def compute_cost(bb):
    d = defaultdict(lambda: defaultdict(list))
    for p in glob.glob(os.path.join(ROOT, "fine_tune", "runs", "final", bb, "*", "*", "*", "seed*", "run_meta.json")):
        r = json.load(open(p))
        if r.get("status") != "completed" or r["loss"] not in METHODS:
            continue
        d[r["dataset"]][r["loss"]].append((r["duration_s"], r["summary"]["peak_mem_gb"], r["summary"]["global_steps"]))
    per_ds, ratios = {}, defaultdict(list)
    for ds, by in d.items():
        per_ds[ds] = {m: {"median_s": float(np.median([x[0] for x in v])), "peak_gb": float(np.max([x[1] for x in v])),
                          "steps": int(v[0][2]), "n": len(v)} for m, v in by.items()}
        for m in ("switch", "dipen_anchor"):
            if m in by and "ce" in by:
                ratios[m].append(per_ds[ds][m]["median_s"] / per_ds[ds]["ce"]["median_s"])
    tot = {m: float(sum(per_ds[ds][m]["median_s"] for ds in per_ds if m in per_ds[ds])) for m in METHODS}
    return {"per_dataset": per_ds, "time_ratio_to_ce": {m: float(np.mean(v)) for m, v in ratios.items()},
            "time_ratio_range": {m: [float(min(v)), float(max(v))] for m, v in ratios.items()},
            "sum_median_s": tot, "peak_gb_max": {m: float(max(per_ds[ds][m]["peak_gb"] for ds in per_ds if m in per_ds[ds])) for m in METHODS}}


def lam_sensitivity(bb):
    sel = json.load(open(os.path.join(HERE, "analysis", "select", "selected_configs.json")))[bb]
    out = {}
    for m in ("switch", "dipen_anchor"):
        spans, rows = [], {}
        for ft, v in sel.items():
            c = v[m]["candidates"]
            accs = {k: x["transfer_val_accuracy"] for k, x in c.items()} if isinstance(c, dict) else {x["config_id"]: x["transfer_val_accuracy"] for x in c}
            spans.append(100 * (max(accs.values()) - min(accs.values())))
            rows[ft] = accs
        out[m] = {"mean_span_pp": float(np.mean(spans)), "max_span_pp": float(np.max(spans)), "per_dataset": rows}
    return out


def overlap_sensitivity(bb, runs):
    flagged = json.load(open(os.path.join(HERE, "analysis", "overlap", "flagged_rows.json")))
    out = {}
    for ft, ev in pairs():
        drop = set(flagged.get("{}:train|{}:test".format(ft, ev), [])) | set(flagged.get("{}:val|{}:test".format(ev, ev), []))
        if not drop:
            continue
        row = {}
        for m in METHODS:
            full, kept = [], []
            for r in runs[(ft, ev, m)].values():
                c = np.asarray(r["per_example"]["correct"], dtype=float)
                mask = np.ones(len(c), bool)
                mask[[i for i in drop if i < len(c)]] = False
                full.append(c.mean()), kept.append(c[mask].mean())
            row[m] = {"full": float(np.mean(full)), "kept": float(np.mean(kept))}
        order_full = sorted(METHODS, key=lambda m: -row[m]["full"])
        order_kept = sorted(METHODS, key=lambda m: -row[m]["kept"])
        out["{}->{}".format(ft, ev)] = {"n_dropped": len(drop), "methods": row,
                                       "max_change_pp": float(max(abs(row[m]["kept"] - row[m]["full"]) for m in METHODS) * 100),
                                       "ranking_unchanged": order_full == order_kept,
                                       "dipen_minus_ce_change_pp": float(100 * ((row["dipen_anchor"]["kept"] - row["ce"]["kept"]) - (row["dipen_anchor"]["full"] - row["ce"]["full"])))}
    return out


def main():
    res = {}
    for bb in BBS:
        runs, base = load_final(bb)
        res[bb] = {"tables": tables(bb, runs, base), "utilization": utilization(bb, runs, base),
                   "compute": compute_cost(bb), "lam_sensitivity": lam_sensitivity(bb),
                   "overlap_sensitivity": overlap_sensitivity(bb, runs)}
    json.dump(res, open(os.path.join(OUT, "paper_numbers.json"), "w"), indent=1)
    for bb in BBS:
        r = res[bb]
        print("==", bb)
        print("utilization:")
        for m, d in r["utilization"].items():
            print("  {:13s} ".format(m) + " ".join("{}={:.4f}".format(k.replace("_mean", ""), v) for k, v in d.items()))
        c = r["compute"]
        print("compute: time ratio to ce", c["time_ratio_to_ce"], "range", c["time_ratio_range"])
        print("  sum of median run times (h):", {m: round(v / 3600, 2) for m, v in c["sum_median_s"].items()}, "peak GB", c["peak_gb_max"])
        for ds, v in sorted(c["per_dataset"].items()):
            print("   ", ds, {m: (round(x["median_s"]), x["steps"], round(x["peak_gb"], 1)) for m, x in v.items()})
        print("lambda sensitivity:", {m: (round(v["mean_span_pp"], 2), round(v["max_span_pp"], 2)) for m, v in r["lam_sensitivity"].items()})
        print("overlap sensitivity:")
        for p, v in r["overlap_sensitivity"].items():
            print("   ", p, "dropped", v["n_dropped"], "max change {:.2f} pp".format(v["max_change_pp"]),
                  "ranking unchanged", v["ranking_unchanged"], "dipen-ce change {:+.2f} pp".format(v["dipen_minus_ce_change_pp"]))


if __name__ == "__main__":
    main()
