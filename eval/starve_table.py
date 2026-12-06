"""Rows of Table starve (regime stress_e5r10: OpenBookQA, 5 epochs, router LR 1e-3) for both backbones. CPU.

Per method at its validation-selected weight, seeds 40-42: ARC-E and ARC-C test accuracy (mean +- SD over seeds),
most-starved expert min u/u_base, share of cells with u/u_base < 0.5 and drift D (all averaged over the two test sets).
Also prints the validation accuracy of each weight tried at seed 40 (selection check).
Writes eval/analysis/final/starve_table.{json,md}.
"""
import glob, json, os, sys
import numpy as np
sys.argv = sys.argv[:1]
import dose_response as dr

OUT = dr.OUT
SELS = {"qwen": {"ce": "default", "kl_anchor": "lam10", "dipen_anchor": "lam0.1"},  # eval/analysis/stress_e5r10/selected_configs.json
        "deepseekmoe": {"ce": "default", "kl_anchor": "lam1", "dipen_anchor": "lam0.1"}}  # same rule on the DS seed-40 validation runs
res, md = {}, []
for bb in ("qwen", "deepseekmoe"):
    md += ["## " + bb, "", "validation accuracy (mean of ARC-E/ARC-C val), seed 40:"]
    for m in ("dipen_anchor", "kl_anchor"):
        for f in sorted(glob.glob(os.path.join(dr.RES, dr.STAGE, bb, "val", "arc_easy", m + "__ft-openbookqa__lam*__seed40.json"))):
            c = f.split("__")[2]
            if "_a" in c:
                continue
            v = [json.load(open(f.replace("arc_easy", ev)))["metrics"]["accuracy"] for ev in dr.EVS
                 if os.path.exists(f.replace("arc_easy", ev))]
            md.append("- {} {}: {:.2f}".format(m, c, 100 * np.mean(v)))
    md += ["", "| method | n | ARC-E | ARC-C | worst | starved % | D |", "|---|---|---|---|---|---|---|"]
    res[bb] = {}
    for m, c in SELS[bb].items():
        per = []
        for s in dr.SEEDS:
            accs = []
            for ev in dr.EVS:
                f = os.path.join(dr.RES, dr.STAGE, bb, "test", ev, "{}__ft-openbookqa__{}__seed{}.json".format(m, c, s))
                accs.append(100 * json.load(open(f))["metrics"]["accuracy"] if os.path.exists(f) else None)
            r = dr.run_metrics(bb, m, c, s)
            if r and None not in accs:
                per.append({"arce": accs[0], "arcc": accs[1], **r})
        g = lambda k: (float(np.mean([p[k] for p in per])), float(np.std([p[k] for p in per], ddof=1)))
        row = {k: g(k) for k in ("arce", "arcc", "worst", "starved", "drift")}
        row["n"] = len(per)
        res[bb][m] = row
        md.append("| {} | {} | {:.2f}±{:.2f} | {:.2f}±{:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(
            m, len(per), *row["arce"], *row["arcc"], row["worst"][0], row["starved"][0], row["drift"][0]))
    md.append("")
json.dump(res, open(os.path.join(OUT, "starve_table.json"), "w"), indent=1)
open(os.path.join(OUT, "starve_table.md"), "w").write("\n".join(md))
print("\n".join(md))
