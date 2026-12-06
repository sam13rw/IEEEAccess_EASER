"""Empirical-Bayes concentration of the routing prior (round-2 review, R2-2 / R2-5).

Generative reading of the anchor prior: the expert usage of a training window of the
PRETRAINED model, theta_w = mean softmax routing over the tokens of W consecutive
microbatches, is a draw theta_w ~ Dir(alpha m). The prior mean m_l is the cached
empirical-Bayes mean (fine_tune/runs/priors); this script estimates alpha per layer from
the spread of theta_w across windows, with the same data loader, batch size and window W
that the regularizer sees in training (seed 40 order), using
  (a) the method of moments, Var(theta_j) = m_j (1 - m_j) / (alpha + 1), pooled over j, and
  (b) maximum likelihood of alpha with m fixed (1-D, scipy).
Also reported for single microbatches (W = 1).

Writes fine_tune/runs/priors/alpha_eb_<backbone>.json. GPU, no training.

Usage: CUDA_VISIBLE_DEVICES=0 python estimate_alpha.py --backbone qwen --datasets openbookqa,arc_easy
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import fire
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from torch.utils.data import DataLoader

from data_loaders import get_loader
from data_loaders.common import make_pad_collate
from loss import forward_with_router
from model_utils import load_base_model, load_tokenizer
from train import DEFAULT_CONFIG, PRIOR_DIR, resolve_recipe

HERE = os.path.dirname(os.path.abspath(__file__))


def _alpha_mom(theta: np.ndarray, m: np.ndarray) -> float:
    var = theta.var(0, ddof=1).sum()
    return float((m * (1 - m)).sum() / var - 1.0)


def _alpha_ml(theta: np.ndarray, m: np.ndarray) -> float:
    th = np.clip(theta, 1e-12, None)
    th = th / th.sum(1, keepdims=True)
    slog = np.log(th).sum(0)  # [N]
    n = th.shape[0]

    def nll(log_a):
        a = np.exp(log_a)
        b = a * m
        return -(n * (gammaln(a) - gammaln(b).sum()) + ((b - 1) * slog).sum())

    r = minimize_scalar(nll, bounds=(np.log(1.0), np.log(1e6)), method="bounded")
    return float(np.exp(r.x))


@torch.no_grad()
def main(backbone: str, datasets: str, seed: int = 40, max_batches: int = 400, chunk: int = 2,
         config: str = DEFAULT_CONFIG):
    with open(config) as f:
        cfg = json.load(f)
    dsets = list(datasets) if isinstance(datasets, (list, tuple)) else [d for d in str(datasets).split(",") if d]
    out_path = os.path.join(PRIOR_DIR, "alpha_eb_{}.json".format(backbone))
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    r0 = resolve_recipe(cfg, backbone, dsets[0])
    tok = load_tokenizer(r0["model_name"], 1024, padding_side="right")
    model = load_base_model(r0["model_name"], enable_router_logits=True, gradient_checkpointing=False,
                            for_training=False, upcast_fp32=r0["upcast_fp32"], fast_moe=r0["fast_moe"])
    model.eval()
    dev = torch.device("cuda")
    for ds in dsets:
        rec = resolve_recipe(cfg, backbone, ds)
        tok.model_max_length = rec["max_seq_length"]
        train_ds = get_loader(ds)(tok, rec["max_seq_length"], seed=seed)["train"]
        g = torch.Generator()
        g.manual_seed(seed)
        loader = DataLoader(train_ds, batch_size=rec["batch_size"], shuffle=True,
                            collate_fn=make_pad_collate(tok.pad_token_id), generator=g)
        sums, counts = [], []  # per microbatch: [L, N] soft-usage sums, token count
        for b_idx, batch in enumerate(loader):
            if b_idx >= max_batches:
                break
            # forward in chunks of `chunk` rows (same soft-usage sums; avoids the full-vocab
            # logits of long RACE batches running out of memory without checkpointing)
            tot, cnt = None, 0
            n_rows = batch["input_ids"].shape[0]
            for r0 in range(0, n_rows, int(chunk)):
                sub = {k: v[r0:r0 + int(chunk)].to(dev) for k, v in batch.items()}
                _, layers = forward_with_router(model, sub, True)
                mask = sub["attention_mask"].reshape(-1).bool()
                part = torch.stack([torch.softmax(lg.float().reshape(-1, lg.shape[-1])[mask], -1).sum(0)
                                    for lg in layers])
                tot = part if tot is None else tot + part
                cnt += int(mask.sum().item())
                del layers, part
            sums.append(tot.cpu().numpy())
            counts.append(cnt)
        S, C = np.stack(sums), np.asarray(counts, dtype=np.float64)   # [B, L, N], [B]
        W = int(rec["usage_window"])
        nw = len(C) // W
        Sw = S[: nw * W].reshape(nw, W, *S.shape[1:]).sum(1)
        Cw = C[: nw * W].reshape(nw, W).sum(1)
        res = {"n_microbatches": int(len(C)), "window": W, "n_windows": int(nw),
               "tokens_per_microbatch": float(C.mean())}
        for tag, ss, cc in (("window", Sw, Cw), ("microbatch", S, C)):
            theta = ss / cc[:, None, None]                     # [n, L, N]
            m = theta.mean(0)
            mom = [_alpha_mom(theta[:, l], m[l]) for l in range(m.shape[0])]
            ml = [_alpha_ml(theta[:, l], m[l]) for l in range(m.shape[0])]
            res[tag] = {"alpha_mom_per_layer": mom, "alpha_ml_per_layer": ml,
                        "alpha_mom_median": float(np.median(mom)), "alpha_ml_median": float(np.median(ml)),
                        "alpha_ml_min": float(np.min(ml)), "alpha_ml_max": float(np.max(ml))}
        out[ds] = res
        print("{} {}: window W={} ({} windows) alpha_ML median {:.0f} [{:.0f}, {:.0f}], MoM median {:.0f};"
              " microbatch alpha_ML median {:.0f}".format(
                  backbone, ds, W, nw, res["window"]["alpha_ml_median"], res["window"]["alpha_ml_min"],
                  res["window"]["alpha_ml_max"], res["window"]["alpha_mom_median"],
                  res["microbatch"]["alpha_ml_median"]), flush=True)
        tmp = out_path + ".tmp"
        json.dump(out, open(tmp, "w"), indent=1)
        os.replace(tmp, out_path)


if __name__ == "__main__":
    sys.exit(fire.Fire(main))
