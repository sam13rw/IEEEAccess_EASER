import json, os, sys, numpy as np
R="/home/samuel2/IEEEAccess/eval/results"; Z=1/140
for BB in ("deepseekmoe","qwen"):
    print("##",BB)
    base={ev:np.asarray(json.load(open(f"{R}/base/{BB}/test/{ev}/base.json"))["router"]["usage_per_layer"]) for ev in ("arc_easy","arc_challenge")}
    print("row sum", base["arc_easy"].sum(-1)[:2], "base min", min(b.min() for b in base.values()), "base %inzone", np.mean([100*(b<Z).mean() for b in base.values()]))
    def m(cond,cid,s):
        out=[]
        for ev,b in base.items():
            f=f"{R}/stress_e5r10/{BB}/test/{ev}/{cond}__ft-openbookqa__{cid}__seed{s}.json"
            if not os.path.exists(f): return None
            u=np.asarray(json.load(open(f))["router"]["usage_per_layer"])
            out.append((u.min(), 100*((u<Z)&(b>=Z)).mean(), 100*(u<0.004).mean(), 100*(u<0.002).mean()))
        return np.mean(out,0)
    rows=[("ce","default")]+[(c,f"lam{l:g}") for c in ("dipen_anchor",) for l in (1e-5,3e-5,1e-4,3e-4,1e-3)]+[(c,f"lam{l:g}") for c in ("kl_anchor","klrev_anchor") for l in (0.001,0.003,0.01,0.03,0.1)]
    for c,cid in rows:
        v=[x for x in (m(c,cid,s) for s in (40,41,42)) if x is not None]
        if v: a=np.mean(v,0); print(f"{c:13s} {cid:9s} n={len(v)} min_u={a[0]:.4f} newzone%={a[1]:.2f} <0.004%={a[2]:.2f} <0.002%={a[3]:.3f}")
