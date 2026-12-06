"""LaTeX rows for the revised paper, generated from the analysis outputs (no hand-copied numbers).

Reads eval/analysis/final/{paper_numbers,routing_strength,retention_summary}.json and writes
paper/generated/*.tex, which access_revised.tex inputs.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "analysis", "final")
GEN = os.path.join(os.path.dirname(HERE), "paper", "revision")
COLS = [("race_middle", "race_high"), ("race_high", "race_middle"), ("arc_easy", "arc_challenge"),
        ("arc_challenge", "arc_easy"), ("boolq", "race_middle"), ("boolq", "race_high"),
        ("openbookqa", "arc_easy"), ("openbookqa", "arc_challenge"), ("math", "gsm8k")]
BB = (("qwen", "Qwen"), ("deepseekmoe", "DeepSeek"))
ROWS = (("base", "Base"), ("ce", "CE"), ("switch", "Switch"), ("dipen_anchor", "Di-Pen"))


def cell(v, sd=None):
    return "{:.1f}".format(v) if sd is None else "{:.1f}{{\\scriptsize$\\pm${:.1f}}}".format(v, sd)


def equivalent(ret, bb, ft, ev, ref="ce"):
    for line in ret[bb]["equivalence"]:
        if line["ft"] == ft and line["eval"] == ev and line["ref"] == ref:
            return line["equivalent"]
    raise KeyError((bb, ft, ev, ref))


def metric_block(num, ret, metric, dagger, cols=COLS):
    out = []
    for bb, name in BB:
        t = num[bb]["tables"]
        for k, (m, label) in enumerate(ROWS):
            cells = []
            for ft, ev in cols:
                r = t["{}->{}".format(ft, ev)][m]
                c = cell(100 * r[metric], None if m == "base" else 100 * r[metric + "_sd"])
                if dagger and m == "dipen_anchor" and equivalent(ret, bb, ft, ev):
                    c += "$^{\\dagger}$"
                cells.append(c)
            out.append("{} & {} & {} \\\\".format(name if k == 0 else "", label, " & ".join(cells)))
        out.append("\\hline")
    return "\n".join(out[:-1])


def routing_table(rs, ret):
    out = []
    for bb, name in BB:
        r = ret[bb]["routing"]
        for k, (m, label) in enumerate(ROWS[1:]):
            x = r[m]
            out.append("{} & {} & {:.3f} & {:.3f} & {:.3f} & {:.3f} & {:.4f} \\\\".format(
                name if k == 0 else "", label, x["overlap_task"], x["top1_task"], x["overlap_mmlu"],
                x["kl_drift_above_base"], x["seed_dispersion"]))
        out.append("\\hline")
    return "\n".join(out[:-1])


def util_table(num):
    out = []
    for bb, name in BB:
        u = num[bb]["utilization"]
        for k, (m, label) in enumerate(ROWS):
            x = u[m]
            out.append("{} & {} & {:.3f} & {:.3f} & {:.3f} & {:.2f} & {:.0f} \\\\".format(
                name if k == 0 else "", label, x["cv_mean"], x["hard_load_cv_mean"], x["entropy_norm_mean"],
                x["max_to_mean_load_mean"], 100 * x["unused_expert_fraction_mean"]))
        out.append("\\hline")
    return "\n".join(out[:-1])


def val_table():
    import csv
    rows = list(csv.DictReader(open(os.path.join(AN, "cells.csv"))))
    get = {(r["backbone"], r["ft"], r["eval"], r["method"]): r for r in rows if r["split"] == "val"}
    out = []
    for bb, name in BB:
        for k, (m, label) in enumerate(ROWS):
            cells = []
            for ft, ev in COLS:
                r = get[(bb, ft, ev, m)]
                cells.append(cell(100 * float(r["accuracy_mean"]), None if m == "base" else 100 * float(r["accuracy_sd"])))
            out.append("{} & {} & {} \\\\".format(name if k == 0 else "", label, " & ".join(cells)))
        out.append("\\hline")
    return "\n".join(out[:-1])


def lam_table():
    sel = json.load(open(os.path.join(HERE, "analysis", "select", "selected_configs.json")))
    order = ("arc_challenge", "arc_easy", "boolq", "math", "openbookqa", "race_high", "race_middle")
    exp = {0.001: "$10^{-3}$", 0.01: "$10^{-2}$", 0.1: "$10^{-1}$"}
    out = []
    for bb, name in BB:
        for k, (m, label) in enumerate((("switch", "Switch"), ("dipen_anchor", "Di-Pen"))):
            out.append("{} & {} & {} \\\\".format(name if k == 0 else "", label,
                       " & ".join(exp[float(sel[bb][ft][m]["lam"])] for ft in order)))
    return "\n".join(out)


def main():
    num = json.load(open(os.path.join(AN, "paper_numbers.json")))
    rs = json.load(open(os.path.join(AN, "routing_strength.json")))
    ret = json.load(open(os.path.join(AN, "retention_summary.json")))
    os.makedirs(GEN, exist_ok=True)
    files = {"tab_accuracy.tex": metric_block(num, ret, "accuracy", True),
             # GSM8K confidence is not a correctness probability (R2-8): calibration over the multiple-choice pairs only
             "tab_ece.tex": metric_block(num, ret, "ece", False, COLS[:-1]),
             "tab_brier.tex": metric_block(num, ret, "brier", False, COLS[:-1]),
             "tab_routing.tex": routing_table(rs, ret),
             "tab_utilization.tex": util_table(num),
             "tab_val_accuracy.tex": val_table(),
             "tab_lambda.tex": lam_table()}
    for f, s in files.items():
        open(os.path.join(GEN, f), "w").write("% generated by eval/paper_tables.py\n" + s + "\n")
        print("==", f), print(s)


if __name__ == "__main__":
    main()
