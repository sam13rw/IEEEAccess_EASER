"""Round-2 pilot (R2-4): pretrained-centred baselines vs CE / Switch / Di-Pen on seed 40.

For each backbone and pilot pair (fine-tune -> eval test set), per method:
  acc, ece       test metrics
  drift D        mean_l KL[Dir(alpha u) || Dir(alpha m)] minus the base model's value
                 (routing_strength.py definition; u = test usage, m = anchor prior)
  js             mean_l Jensen-Shannon divergence between the run's test usage and the BASE
                 model's test usage (independent of the Dirichlet family; R2-8)
  overlap        per-token top-K overlap with the pretrained router on the test prompts
  ov_mmlu        same on 500 MMLU prompts
Writes eval/analysis/final/pilot_baselines.{json,md}.  CPU only.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from analyze import _load_anchor_prior, dirichlet_kl_np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "analysis", "final")
ALPHA = 70.0
SEED = 40
METHODS = ["ce", "switch", "dipen_anchor", "kl_anchor", "l2_anchor", "l2sp_router", "distill", "frozen_router"]
NAME = {"ce": "CE", "switch": "Switch", "dipen_anchor": "Di-Pen", "kl_anchor": "KL-anchor",
        "l2_anchor": "L2-anchor", "l2sp_router": "L2-SP router", "distill": "Distill",
        "frozen_router": "Frozen router"}
PAIRS = [("openbookqa", "arc_easy"), ("openbookqa", "arc_challenge"), ("arc_easy", "arc_challenge"),
         ("boolq", "race_middle"), ("boolq", "race_high")]


def js(p, q):
    p, q = np.clip(p, 1e-12, None), np.clip(q, 1e-12, None)
    m = 0.5 * (p + q)
    return 0.5 * (p * np.log(p / m)).sum(-1) + 0.5 * (q * np.log(q / m)).sum(-1)


def one(bb):
    rows = {}
    for ft, ev in PAIRS:
        prior = np.asarray(_load_anchor_prior(bb, ft), dtype=np.float64)
        base = json.load(open(glob.glob(os.path.join(RES, "base", bb, "test", ev, "base.json"))[0]))
        bu = np.asarray(base["router"]["usage_per_layer"], dtype=np.float64)
        b_kl = float(np.mean(dirichlet_kl_np(bu, prior, ALPHA)))
        row = {}
        for m in METHODS:
            fs = glob.glob(os.path.join(RES, "final", bb, "test", ev, "{}__ft-{}__*__seed{}.json".format(m, ft, SEED)))
            if len(fs) != 1:
                continue
            r = json.load(open(fs[0]))
            u = np.asarray(r["router"]["usage_per_layer"], dtype=np.float64)
            ov = glob.glob(os.path.join(RES, "retention", "final", bb, "overlap",
                                        "{}__ft-{}__{}__seed{}.json".format(m, ft, r["config_id"], SEED)))
            o = json.load(open(ov[0]))["targets"] if ov else None
            row[m] = {"cid": r["config_id"], "acc": r["metrics"]["accuracy"], "ece": r["metrics"]["ece"],
                      "drift": float(np.mean(dirichlet_kl_np(u, prior, ALPHA))) - b_kl,
                      "js": float(np.mean(js(u, bu))),
                      "overlap": o["{}:test".format(ev)]["overlap_mean"] if o else None,
                      "ov_mmlu": o["mmlu:retention"]["overlap_mean"] if o else None}
        rows["{}->{}".format(ft, ev)] = row
    return rows


def main():
    out = {bb: one(bb) for bb in ("qwen", "deepseekmoe")}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "pilot_baselines.json"), "w"), indent=1)
    lines = ["# Pilot: pretrained-centred baselines (seed {}, test)".format(SEED), ""]
    for bb, rows in out.items():
        for key in ("drift", "js", "overlap", "ov_mmlu", "acc", "ece"):
            lines.append("## {} {}".format(bb, key))
            lines.append("| pair | " + " | ".join(NAME[m] for m in METHODS) + " |")
            lines.append("|---" * (len(METHODS) + 1) + "|")
            for pair, row in rows.items():
                vals = []
                for m in METHODS:
                    v = row.get(m, {}).get(key)
                    vals.append("-" if v is None else ("{:.2f}".format(100 * v) if key == "acc" else "{:.4f}".format(v)))
                lines.append("| {} | ".format(pair) + " | ".join(vals) + " |")
            # mean over pairs where all present
            means = []
            for m in METHODS:
                v = [row[m][key] for row in rows.values() if m in row and row[m].get(key) is not None]
                means.append("-" if not v else ("{:.2f}".format(100 * np.mean(v)) if key == "acc" else "{:.4f}".format(np.mean(v))))
            lines.append("| **mean** | " + " | ".join(means) + " |")
            lines.append("")
    open(os.path.join(OUT, "pilot_baselines.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
