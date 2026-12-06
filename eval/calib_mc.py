"""Pair-level calibration comparison over the multiple-choice pairs only (round 2, R2-8). CPU.

GSM8K answers are free-form, and its length-normalised answer confidence is not a correctness probability
(mean confidence 0.91 at accuracies 0.07 to 0.44), so ECE and Brier on MATH -> GSM8K are dropped. Recomputes
the pair-level Wilcoxon tests of analyze.py from eval/analysis/final/comparisons.csv with accuracy over all
nine pairs and ECE / Brier over the eight multiple-choice pairs, Holm-adjusted over the same twelve tests.
Writes eval/analysis/final/pair_level_mc.json.
"""
import csv
import json
import os

import numpy as np
from scipy import stats

from analyze import holm

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "analysis", "final")
rows = list(csv.DictReader(open(os.path.join(AN, "comparisons.csv"))))
out = []
for bb in ("qwen", "deepseekmoe"):
    for cmpn in ("dipen_anchor-ce", "dipen_anchor-switch"):
        for m in ("accuracy", "ece", "brier"):
            d = [float(r["diff"]) for r in rows if (r["backbone"], r["comparison"], r["metric"]) == (bb, cmpn, m)
                 and not (m != "accuracy" and r["eval"] == "gsm8k")]
            wins = sum(1 for x in d if (x > 0 if m == "accuracy" else x < 0))
            out.append({"backbone": bb, "comparison": cmpn, "metric": m, "n_pairs": len(d), "proposed_wins": wins,
                        "mean_diff": float(np.mean(d)), "wilcoxon_p": float(stats.wilcoxon(d).pvalue)})
for r, a in zip(out, holm(np.array([r["wilcoxon_p"] for r in out]))):
    r["wilcoxon_p_holm"] = float(a)
json.dump(out, open(os.path.join(AN, "pair_level_mc.json"), "w"), indent=1)
for r in out:
    print("{backbone:12s} {comparison:20s} {metric:9s} n={n_pairs} wins={proposed_wins} mean={mean_diff:+.4f} p={wilcoxon_p:.3f} holm={wilcoxon_p_holm:.3f}".format(**r))
