"""Round-2 extra analyses (R2-5, R2-6, R2-9). CPU.
 realistic: routed-expert LoRA + native router aux 0.001 + 2 epochs (Qwen, OpenBookQA -> ARC, seeds 40-41)
 ramp:      lambda ramp fraction {0, 0.2 (default, from the final stage), 0.5} (Qwen, OBQA lam 0.01 and ARC-E lam 0.001, seeds 40-42)
 prior:     prior sample size (k microbatches of 8 vs the full-data prior) and estimation cost
Writes eval/analysis/final/extra_r2.{json,md}."""
import glob, json, os, sys
import numpy as np
sys.argv = sys.argv[:1]
import dose_response as dr

out, md = {}, []
def stage_metrics(stage, cond, cid, ft, evs, seeds, bb="qwen"):
    dr.FT, dr.STAGE, dr.EVS = ft, stage, evs
    per = {}
    for s in seeds:
        r = dr.run_metrics(bb, cond, cid, s)
        if r:
            per[s] = r
    return per

def summ(per):
    ks = next(iter(per.values())).keys()
    return {k: (float(np.mean([p[k] for p in per.values()])), float(np.std([p[k] for p in per.values()], ddof=1)) if len(per) > 1 else 0.0) for k in ks} | {"n": len(per)}

# realistic
md += ["## Realistic setting (Qwen, routed-expert LoRA + native aux 0.001, 2 epochs, OBQA -> ARC-E/ARC-C)", "",
       "| method | n | acc | worst | starved % | D |", "|---|---|---|---|---|---|"]
out["realistic"] = {}
for m, c in (("ce", "default"), ("kl_anchor", "lam1"), ("kl_anchor", "lam10"), ("dipen_anchor", "lam0.01")):
    s = summ(stage_metrics("realistic", m, c, "openbookqa", ("arc_easy", "arc_challenge"), (40, 41, 42)))
    out["realistic"][m + "_" + c] = s
    md.append("| {} {} | {} | {:.2f}±{:.2f} | {:.3f} | {:.2f} | {:.3f} |".format(m, c, s["n"], *s["acc"], s["worst"][0], s["starved"][0], s["drift"][0]))
# same seeds, main recipe, for reference
md += ["", "main recipe (final stage), same seeds 40-42:", ""]
for m, c in (("ce", "default"), ("dipen_anchor", "lam0.01")):
    s = summ(stage_metrics("final", m, c, "openbookqa", ("arc_easy", "arc_challenge"), (40, 41, 42)))
    out["realistic"]["main_" + m] = s
    md.append("- {}: acc {:.2f}, worst {:.3f}, starved {:.2f}%, D {:.3f}".format(m, s["acc"][0], s["worst"][0], s["starved"][0], s["drift"][0]))

# ramp
md += ["", "## Ramp fraction (Di-Pen at the selected lambda, seeds 40-42)", "",
       "| fine-tune | lam | ramp | n | acc | D |", "|---|---|---|---|---|---|"]
out["ramp"] = {}
for bb, ft, lam, evs in (("qwen", "openbookqa", "lam0.01", ("arc_easy", "arc_challenge")), ("qwen", "arc_easy", "lam0.001", ("arc_challenge",)),
                         ("deepseekmoe", "openbookqa", "lam0.01", ("arc_easy", "arc_challenge")), ("deepseekmoe", "arc_easy", "lam0.01", ("arc_challenge",))):
    for r, stage, cid in (("0", "ramp", lam + "_r0"), ("0.2", "final", lam), ("0.5", "ramp", lam + "_r0.5")):
        s = summ(stage_metrics(stage, "dipen_anchor", cid, ft, evs, (40, 41, 42), bb))
        out["ramp"]["{}_{}_{}".format(bb, ft, r)] = s
        md.append("| {} {} | {} | {} | {} | {:.2f}±{:.2f} | {:.3f}±{:.3f} |".format(bb, ft, lam, r, s["n"], *s["acc"], *s["drift"]))
    s = summ(stage_metrics("final", "ce", "default", ft, evs, (40, 41, 42), bb))
    md.append("| {} {} | CE | - | {} | {:.2f}±{:.2f} | {:.3f}±{:.3f} |".format(bb, ft, s["n"], *s["acc"], *s["drift"]))
    out["ramp"]["{}_{}_ce".format(bb, ft)] = s

# prior sample size and cost
md += ["", "## Prior sample size (Dirichlet KL at alpha 70 to the full-data prior; max relative usage error)", "",
       "| backbone | dataset | n train | k=25 | k=50 | k=100 | k=200 | cost of 200-batch prior (s) |", "|---|---|---|---|---|---|---|---|"]
out["prior"] = {}
for bb in ("qwen", "deepseekmoe"):
    d = json.load(open(os.path.join(os.path.dirname(dr.HERE), "fine_tune", "runs", "priors", "prior_sensitivity_{}.json".format(bb))))
    out["prior"][bb] = d
    for ds, v in d.items():
        cells = ["{:.4f} / {:.3f}".format(np.mean([x["kl70"] for x in v["by_k"][k]]), np.mean([x["maxrel"] for x in v["by_k"][k]])) for k in ("25", "50", "100", "200")]
        md.append("| {} | {} | {} | {} | {:.0f} |".format(bb, ds, v["n_train"], " | ".join(cells), v["prior_cost_s_200_batches"]))
json.dump(out, open(os.path.join(dr.OUT, "extra_r2.json"), "w"), indent=1)
open(os.path.join(dr.OUT, "extra_r2.md"), "w").write("\n".join(md))
print("\n".join(md))
