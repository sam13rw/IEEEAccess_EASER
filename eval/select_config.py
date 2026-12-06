"""Choose one configuration per (backbone, fine-tune dataset, loss) from VALIDATION results only.

Rule (experiment_config.json -> selection): maximise transfer-validation accuracy (mean over
the fine-tune dataset's paired eval datasets, on their validation slices); configurations
within `tolerance_pp` percentage points of the best are tied, and the tied configuration
with the lowest transfer-validation ECE wins. Only runs trained with the selection seed
are considered. The rule is identical for every loss.

Guard: for stage 'select' the script refuses to run if any TEST result exists for that
stage, so selection can never see test data.

Usage:
    python select_config.py --stage smoke
    python select_config.py --stage select
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import fire
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")


def main(stage: str = "select", seed: int = None):
    with open(os.path.join(ROOT, "experiment_config.json")) as f:
        cfg = json.load(f)
    seed = int(seed if seed is not None else cfg["selection_seed"])
    tol = float(cfg["selection"]["tolerance_pp"]) / 100.0
    if stage == "select" and glob.glob(os.path.join(RESULTS, stage, "*", "test", "*", "*.json")):
        raise RuntimeError("test results exist under results/select; selection must use validation only")

    # val[(backbone, ft, loss, cid)][eval_ds] = metrics
    val = defaultdict(dict)
    lam_of = {}
    for path in glob.glob(os.path.join(RESULTS, stage, "*", "val", "*", "*.json")):
        with open(path) as f:
            r = json.load(f)
        if r.get("seed") != seed:
            continue
        # A non-default Di-Pen concentration (config id '..._a<alpha>') is selected as its own
        # method, so lambda is never chosen across different alphas.
        cond = r["condition"]
        if "_a" in str(r["config_id"]):
            cond = "{}_a{}".format(cond, str(r["config_id"]).split("_a", 1)[1])
        key = (r["backbone"], r["fine_tune_dataset"], cond, r["config_id"])
        val[key][r["eval_dataset"]] = r["metrics"]
        lam_of[key] = r["provenance"].get("lam")

    grouped = defaultdict(list)
    for (bb, ft, loss, cid), per_ds in val.items():
        transfer = cfg["pairing"][ft]
        if not all(ev in per_ds for ev in transfer):
            continue
        acc = float(np.mean([per_ds[ev]["accuracy"] for ev in transfer]))
        ece = float(np.mean([per_ds[ev]["ece"] for ev in transfer]))
        brier = float(np.mean([per_ds[ev]["brier"] for ev in transfer]))
        indom = per_ds.get(ft, {}).get("accuracy")
        grouped[(bb, ft, loss)].append({
            "config_id": cid, "lam": lam_of[(bb, ft, loss, cid)], "transfer_val_accuracy": acc,
            "transfer_val_ece": ece, "transfer_val_brier": brier, "in_domain_val_accuracy": indom,
        })

    out = defaultdict(lambda: defaultdict(dict))
    for (bb, ft, loss), cands in sorted(grouped.items()):
        best = max(c["transfer_val_accuracy"] for c in cands)
        tied = [c for c in cands if c["transfer_val_accuracy"] >= best - tol - 1e-12]
        win = min(tied, key=lambda c: (c["transfer_val_ece"], -c["transfer_val_accuracy"]))
        out[bb][ft][loss] = {**win, "n_candidates": len(cands),
                             "candidates": sorted(cands, key=lambda c: -c["transfer_val_accuracy"])}
        print("{:6s} {:14s} {:14s} -> {:10s} acc={:.4f} ece={:.4f} ({} cfgs)".format(
            bb, ft, loss, win["config_id"], win["transfer_val_accuracy"], win["transfer_val_ece"], len(cands)))

    odir = os.path.join(HERE, "analysis", stage)
    os.makedirs(odir, exist_ok=True)
    with open(os.path.join(odir, "selected_configs.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", os.path.join(odir, "selected_configs.json"))


if __name__ == "__main__":
    fire.Fire(main)
