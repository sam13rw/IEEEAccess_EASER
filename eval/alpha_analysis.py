"""H1 / R2-5: Di-Pen concentration sweep vs KL anchoring and CE (main recipe). CPU.

Di-Pen at alpha = 70 is the main grid (stage final); alpha in {10, 20, 280} is stage `alpha`
(each with lambda selected on validation for that alpha). KL anchoring and CE come from stage
final. Per (backbone, pair), mean over the seeds every method has, of:
  acc, drift D (Dirichlet, alpha 70), js (Jensen-Shannon to base usage; independent of the
  Dirichlet family), overlap (token top-K overlap with the pretrained router), worst
  (mean over layers of min_j u_j / u_base_j), rare / common (mean |log u/u_base| on the bottom /
  top decile of the prior), and the theory-predicted contrast rare - common.
Writes eval/analysis/final/alpha_analysis.{json,md}.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

from analyze import _load_anchor_prior, dirichlet_kl_np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "analysis", "final")
PAIRS = [("openbookqa", "arc_easy"), ("openbookqa", "arc_challenge"), ("arc_easy", "arc_challenge")]
SEEDS = (40, 41, 42)


def js(p, q):
    p, q = np.clip(p, 1e-12, None), np.clip(q, 1e-12, None)
    m = 0.5 * (p + q)
    return 0.5 * (p * np.log(p / m)).sum(-1) + 0.5 * (q * np.log(q / m)).sum(-1)


def methods(bb, ft, ev):
    """label -> {seed: (result_json, overlap_or_None)}"""
    out = defaultdict(dict)
    for stage, cond, pat in (("final", "ce", "ce__ft-{}__default__seed{}.json"),
                             ("final", "kl_anchor", "kl_anchor__ft-{}__*__seed{}.json"),
                             ("final", "dipen_anchor", "dipen_anchor__ft-{}__lam*__seed{}.json"),
                             ("alpha", "dipen_anchor", "dipen_anchor__ft-{}__*_a*__seed{}.json")):
        for s in SEEDS:
            for f in glob.glob(os.path.join(RES, stage, bb, "test", ev, pat.format(ft, s))):
                r = json.load(open(f))
                cid = r["config_id"]
                if stage == "final" and "_a" in cid:
                    continue
                label = cond if stage == "final" and cond != "dipen_anchor" else \
                    "dipen_a{}".format(cid.split("_a")[1] if "_a" in cid else "70")
                ov = os.path.join(RES, "retention", stage, bb, "overlap",
                                  "{}__ft-{}__{}__seed{}.json".format(cond, ft, cid, s))
                o = json.load(open(ov))["targets"]["{}:test".format(ev)]["overlap_mean"] if os.path.exists(ov) else None
                out[label][s] = (r, o, cid)
    return out


def main():
    res, md = {}, ["# Alpha sweep vs KL anchoring (main recipe, seeds 40-42)", ""]
    for bb in [a for a in sys.argv[1:]] or ["qwen", "deepseekmoe"]:
        res[bb] = {}
        for ft, ev in PAIRS:
            prior = np.asarray(_load_anchor_prior(bb, ft), float)
            bp = glob.glob(os.path.join(RES, "base", bb, "test", ev, "base.json"))
            if not bp:
                continue
            bu = np.asarray(json.load(open(bp[0]))["router"]["usage_per_layer"], float)
            b_kl = float(np.mean(dirichlet_kl_np(bu, prior, 70.0)))
            rare = prior <= np.quantile(prior, 0.1, axis=1, keepdims=True)
            common = prior >= np.quantile(prior, 0.9, axis=1, keepdims=True)
            ms = methods(bb, ft, ev)
            rows = {}
            for label, by in sorted(ms.items()):
                vals = defaultdict(list)
                for s, (r, o, cid) in by.items():
                    u = np.asarray(r["router"]["usage_per_layer"], float)
                    dev = np.abs(np.log(np.clip(u, 1e-12, None) / bu))
                    vals["acc"].append(100 * r["metrics"]["accuracy"])
                    vals["drift"].append(float(np.mean(dirichlet_kl_np(u, prior, 70.0))) - b_kl)
                    vals["js"].append(1e3 * float(np.mean(js(u, bu))))
                    vals["worst"].append(float((u / bu).min(1).mean()))
                    vals["rare"].append(float(dev[rare].mean()))
                    vals["common"].append(float(dev[common].mean()))
                    if o is not None:
                        vals["overlap"].append(o)
                rows[label] = {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))
                               for k, v in vals.items()}
                rows[label]["cid"] = sorted({c for _, _, c in by.values()})
            res[bb]["{}->{}".format(ft, ev)] = rows
            md += ["## {} {}->{}".format(bb, ft, ev), "",
                   "| method | n | acc | drift | JS x1e3 | overlap | worst u/u_base | rare dev | common dev |",
                   "|---|---|---|---|---|---|---|---|---|"]
            order = ["ce", "kl_anchor", "dipen_a10", "dipen_a20", "dipen_a70", "dipen_a280"]
            for label in order:
                if label not in rows:
                    continue
                r = rows[label]
                f = lambda k, p=3: "-" if k not in r else "{:.{p}f}±{:.{p}f}".format(r[k][0], r[k][1], p=p)  # noqa: E731
                md.append("| {} {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    label, r["cid"], r["acc"][2], f("acc", 2), f("drift"), f("js", 3), f("overlap", 4),
                    f("worst"), f("rare", 4), f("common", 4)))
            md.append("")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "alpha_analysis.json"), "w"), indent=1)
    open(os.path.join(OUT, "alpha_analysis.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
