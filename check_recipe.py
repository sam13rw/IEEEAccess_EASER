"""Fail if runs of different loss conditions used different training recipes.

For every (stage, backbone, dataset) all completed runs must share one recipe hash
(train.resolve_recipe: optimizer, LR, schedule, batch, LoRA, data split, padding, window).

Usage: python check_recipe.py [--stage smoke]
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import fire

ROOT = os.path.dirname(os.path.abspath(__file__))


def main(stage: str = None):
    pattern = os.path.join(ROOT, "fine_tune", "runs", stage or "*", "*", "*", "*", "*", "*", "run_meta.json")
    groups = defaultdict(lambda: defaultdict(list))
    for p in glob.glob(pattern):
        with open(p) as f:
            m = json.load(f)
        if m.get("status") != "completed" or str(m.get("stage", "")).endswith("_debug"):
            continue
        groups[(m["stage"], m["backbone"], m["dataset"])][m["recipe_hash"]].append(
            "{}/{}/seed{}".format(m["loss"], m["config_id"], m["seed"]))
    bad = 0
    for key, hashes in sorted(groups.items()):
        n = sum(len(v) for v in hashes.values())
        if len(hashes) == 1:
            print("OK   {} {} {}: {} runs, recipe {}".format(*key, n, next(iter(hashes))))
        else:
            bad += 1
            print("FAIL {} {} {}: {} recipes".format(*key, len(hashes)))
            for h, runs in hashes.items():
                print("      {}: {}".format(h, ", ".join(sorted(runs))))
    if not groups:
        print("no completed runs found")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    fire.Fire(main)
