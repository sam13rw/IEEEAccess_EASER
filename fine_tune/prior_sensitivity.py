"""Prior-estimation sample size and cost (round-2 review, R2-5 / R2-9). GPU, no training.

The empirical Bayes prior m_l (train.py: estimate_base_usage) is the pretrained model's mean routing
over the first `anchor_max_batches` (200) training microbatches. Here, for each dataset, the prior is
re-estimated from k in {25, 50, 100, 200} microbatches of three different random orders of the
training rows and compared with the prior actually used in training (cached in runs/priors):
  kl70   mean over layers of KL[Dir(70 m_k) || Dir(70 m_used)]  (the penalty's own divergence)
  maxrel max over layers and experts of |m_k - m_used| / m_used
and the wall-clock time per microbatch gives the cost of the 200-batch estimate.
Writes runs/priors/prior_sensitivity_<backbone>.json.

Usage: CUDA_VISIBLE_DEVICES=0 python prior_sensitivity.py --backbone qwen --datasets openbookqa,arc_easy,boolq
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import fire
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_loaders import get_loader
from data_loaders.common import make_pad_collate
from loss import dirichlet_kl, forward_with_router
from model_utils import load_base_model, load_tokenizer
from train import DEFAULT_CONFIG, PRIOR_DIR, resolve_recipe

KS = (25, 50, 100, 200)
ORDERS = (1, 2, 3)


@torch.no_grad()
def usage_sums(model, loader, dev, n_batches, chunk=2):
    """Per-microbatch [L, N] soft-usage sums and token counts for the first n_batches."""
    out, t0 = [], time.time()
    for b_idx, batch in enumerate(loader):
        if b_idx >= n_batches:
            break
        tot, cnt = None, 0
        for r0 in range(0, batch["input_ids"].shape[0], chunk):
            sub = {k: v[r0:r0 + chunk].to(dev) for k, v in batch.items()}
            _, layers = forward_with_router(model, sub, True)
            mask = sub["attention_mask"].reshape(-1).bool()
            part = torch.stack([torch.softmax(lg.float().reshape(-1, lg.shape[-1])[mask], -1).sum(0) for lg in layers])
            tot = part if tot is None else tot + part
            cnt += int(mask.sum().item())
        out.append((tot.cpu(), cnt))
    torch.cuda.synchronize()
    return out, (time.time() - t0) / max(1, len(out))


def main(backbone: str, datasets: str, config: str = DEFAULT_CONFIG):
    with open(config) as f:
        cfg = json.load(f)
    dsets = list(datasets) if isinstance(datasets, (list, tuple)) else [d for d in str(datasets).split(",") if d]
    r0 = resolve_recipe(cfg, backbone, dsets[0])
    tok = load_tokenizer(r0["model_name"], 1024, padding_side="right")
    model = load_base_model(r0["model_name"], enable_router_logits=True, gradient_checkpointing=False,
                            for_training=False, upcast_fp32=r0["upcast_fp32"], fast_moe=r0["fast_moe"])
    model.eval()
    dev = torch.device("cuda")
    out_path = os.path.join(PRIOR_DIR, "prior_sensitivity_{}.json".format(backbone))
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for ds in dsets:
        rec = resolve_recipe(cfg, backbone, ds)
        used = torch.load(os.path.join(PRIOR_DIR, "{}_{}_{}.pt".format(backbone, ds, rec["split_hash"]))).double()
        train_ds = get_loader(ds)(tok, rec["max_seq_length"], seed=40)["train"]
        collate = make_pad_collate(tok.pad_token_id)
        row = {"n_train": len(train_ds), "batch_size": rec["batch_size"], "by_k": {}}
        for order in ORDERS:
            g = torch.Generator()
            g.manual_seed(1000 + order)
            loader = DataLoader(train_ds, batch_size=rec["batch_size"], shuffle=True, collate_fn=collate, generator=g)
            sums, sec_per_batch = usage_sums(model, loader, dev, max(KS))
            row.setdefault("sec_per_microbatch", []).append(sec_per_batch)
            for k in KS:
                kk = min(k, len(sums))
                S = torch.stack([s for s, _ in sums[:kk]]).sum(0).double()
                C = float(sum(c for _, c in sums[:kk]))
                mk = S / C
                mk = mk / mk.sum(-1, keepdim=True)
                kl = float(dirichlet_kl(mk, used, 70.0).mean())
                maxrel = float(((mk - used).abs() / used).max())
                row["by_k"].setdefault(str(k), []).append({"order": order, "batches": kk, "kl70": kl, "maxrel": maxrel})
        row["prior_cost_s_200_batches"] = float(np.mean(row["sec_per_microbatch"]) * min(200, len(sums)))
        res[ds] = row
        summ = {k: (np.mean([v["kl70"] for v in vs]), np.max([v["maxrel"] for v in vs])) for k, vs in row["by_k"].items()}
        print("{} {}: ".format(backbone, ds) + "; ".join("k={}: KL70 {:.4f}, max rel {:.3f}".format(k, a, b) for k, (a, b) in summ.items())
              + "; cost of the 200-batch prior {:.0f} s".format(row["prior_cost_s_200_batches"]), flush=True)
        tmp = out_path + ".tmp"
        json.dump(res, open(tmp, "w"), indent=1)
        os.replace(tmp, out_path)


if __name__ == "__main__":
    sys.exit(fire.Fire(main))
