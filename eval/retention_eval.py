"""Forgetting and token-level routing preservation for one fine-tuned run (or the base model).

1. Retention: accuracy / ECE / Brier on general-ability benchmarks that no run is trained or
   selected on (retention_sets.py), with the main multiple-choice harness. Forgetting of a
   run is its score minus the base model's score on the same items.
2. Routing overlap (fine-tuned runs only): for every non-padding token of a fixed set of
   prompts, the top-K experts chosen by the fine-tuned router are compared with the top-K
   experts the pretrained router chooses for the SAME token (same model load, adapter
   disabled). Reported per layer and averaged: overlap = |TopK_ft & TopK_base| / K, and
   top-1 agreement. Prompts: the first `overlap_n` test items of every evaluation dataset
   paired with the fine-tune dataset, and the first `overlap_n` MMLU retention items.

Outputs (idempotent, skipped when present):
  results/retention/<stage|base>/<backbone>/<benchmark>/<cond>__ft-<ft>__<cid>__seed<s>.json
  results/retention/<stage>/<backbone>/overlap/<cond>__ft-<ft>__<cid>__seed<s>.json

Usage:
  python retention_eval.py --backbone qwen --condition dipen_anchor --fine_tune_dataset arc_easy \
      --config_id lam0.001 --seed 40
  python retention_eval.py --backbone qwen --condition base
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import time

import fire
import numpy as np
import torch
import transformers

import retention_sets
from eval_datasets import get_eval_module
from metrics import accuracy, brier, expected_calibration_error
from model_utils import load_for_eval
from moe_backbone_utils import is_router_gate_module
from scoring import score_mcq_batch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS_ROOT = os.path.join(ROOT, "fine_tune", "runs")
OUT_ROOT = os.path.join(HERE, "results", "retention")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%X")
log = logging.getLogger("retention")


def _name(condition, ft, cid, seed):
    return "base.json" if condition == "base" else "{}__ft-{}__{}__seed{}.json".format(condition, ft, cid, seed)


def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def score_benchmark(model, tok, examples, bs, n_bins, device):
    per = {"correct": [], "conf": [], "brier": [], "pred": [], "gold": []}
    for s in range(0, len(examples), bs):
        batch = examples[s:s + bs]
        for ex, probs in zip(batch, score_mcq_batch(model, tok, [e["prompt"] for e in batch],
                                                    [e["num_options"] for e in batch], device)):
            gold, pred = int(ex["gold_index"]), int(np.argmax(probs))
            onehot = np.zeros_like(probs)
            onehot[gold] = 1.0
            per["correct"].append(1.0 if pred == gold else 0.0)
            per["conf"].append(float(probs[pred]))
            per["brier"].append(float(np.sum((probs - onehot) ** 2)))
            per["pred"].append(pred)
            per["gold"].append(gold)
    metrics = {"accuracy": accuracy(per["correct"]),
               "ece": expected_calibration_error(per["conf"], per["correct"], n_bins),
               "brier": brier(per["brier"])}
    return metrics, per


class TopKCapture:
    """Forward hooks on every router gate that keep the top-K expert ids of the last pass."""

    def __init__(self, model, k):
        self.k, self.handles, self.top = k, [], {}
        for name, m in model.named_modules():
            if is_router_gate_module(name, m):
                i = len(self.handles)
                self.handles.append(m.register_forward_hook(self._hook(i)))
        if not self.handles:
            raise RuntimeError("no router gates found")

    def _hook(self, i):
        def h(_m, _inp, out):
            logits = out[0] if isinstance(out, (tuple, list)) else out
            self.top[i] = torch.topk(logits.reshape(-1, logits.shape[-1]).float(), self.k, dim=-1).indices
        return h

    def close(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def routing_overlap(model, tok, prompts, k, bs, device):
    base = model.get_base_model()
    body = base.model
    cap = TopKCapture(model, k)
    n_layers = len(cap.handles)
    ov_sum = np.zeros(n_layers)
    t1_sum = np.zeros(n_layers)
    n_tok = 0
    prev = tok.padding_side
    tok.padding_side = "right"
    try:
        for s in range(0, len(prompts), bs):
            enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True, truncation=True,
                      max_length=1024).to(device)
            keep = enc["attention_mask"].reshape(-1).bool()
            body(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            ft_top = {i: t[keep] for i, t in cap.top.items()}
            with model.disable_adapter():
                body(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            for i in range(n_layers):
                a, b = ft_top[i], cap.top[i][keep]
                inter = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).sum(-1).float()
                ov_sum[i] += float((inter / k).sum())
                t1_sum[i] += float((a[:, 0] == b[:, 0]).sum())  # topk is sorted: column 0 = top-1
            n_tok += int(keep.sum())
    finally:
        tok.padding_side = prev
        cap.close()
    per_layer = (ov_sum / max(n_tok, 1)).tolist()
    top1 = (t1_sum / max(n_tok, 1)).tolist()
    return {"overlap_mean": float(np.mean(per_layer)), "overlap_per_layer": per_layer,
            "top1_mean": float(np.mean(top1)), "top1_per_layer": top1, "n_tokens": n_tok}


def main(backbone, condition, fine_tune_dataset=None, config_id=None, seed=None, stage="final",
         benchmarks=",".join(retention_sets.BENCHMARKS), overlap_n=500, force=False):
    with open(os.path.join(ROOT, "experiment_config.json")) as f:
        cfg = json.load(f)
    ecfg, bcfg = cfg["evaluation"], cfg["backbones"][backbone]
    sdir = "base" if condition == "base" else stage
    name = _name(condition, fine_tune_dataset, config_id, seed)
    benches = [b for b in str(benchmarks).split(",") if b]
    todo = [b for b in benches if force or not os.path.exists(os.path.join(OUT_ROOT, sdir, backbone, b, name))]
    ov_path = os.path.join(OUT_ROOT, sdir, backbone, "overlap", name)
    do_overlap = condition != "base" and (force or not os.path.exists(ov_path))
    if not todo and not do_overlap:
        log.info("all outputs exist: %s", name)
        return

    adapter = None
    if condition != "base":
        adapter = os.path.join(RUNS_ROOT, stage, backbone, fine_tune_dataset, condition, config_id,
                               "seed{}".format(seed))
        with open(os.path.join(adapter, "run_meta.json")) as f:
            run_meta = json.load(f)
        if run_meta.get("status") != "completed":
            raise RuntimeError("adapter run not completed: {}".format(adapter))
    torch.manual_seed(int(ecfg["decoding_seed"]))
    transformers.logging.set_verbosity_error()
    # One model load per GPU at a time: loading peaks above the steady footprint, and two
    # retention processes share each GPU.
    lock = open("/tmp/retention_load_gpu{}.lock".format(os.environ.get("CUDA_VISIBLE_DEVICES", "0")), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        fast = bool(cfg["training"].get("fast_moe", False))
        if adapter is not None and "fast_moe" in run_meta.get("recipe", {}):
            fast = bool(run_meta["recipe"]["fast_moe"])  # runs with adapted routed experts: False
        model, tok = load_for_eval(bcfg["model_name"], adapter, fast_moe=fast)
        torch.cuda.empty_cache()
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    device = torch.device("cuda")
    bs = int(ecfg.get("retention_batch_size", ecfg["mcq_batch_size"]["default"]))
    common = {"backbone": backbone, "condition": condition, "fine_tune_dataset": fine_tune_dataset,
              "config_id": config_id, "seed": seed, "stage": sdir, "adapter_path": adapter}

    for b in todo:
        t0 = time.time()
        metrics, per = score_benchmark(model, tok, retention_sets.load(b), bs, int(ecfg["ece_bins"]), device)
        _dump(os.path.join(OUT_ROOT, sdir, backbone, b, name),
              {**common, "benchmark": b, "n_examples": len(per["correct"]), "metrics": metrics,
               "per_example": per, "time_s": round(time.time() - t0, 1)})
        log.info("%s %s %s acc=%.4f ece=%.4f (%d ex, %.0fs)", backbone, name, b, metrics["accuracy"],
                 metrics["ece"], len(per["correct"]), time.time() - t0)

    if do_overlap:
        t0 = time.time()
        sets = {"{}:test".format(ev): [e["prompt"] for e in get_eval_module(ev).load("test")[:overlap_n]]
                for ev in cfg["pairing"][fine_tune_dataset]}
        sets["mmlu:retention"] = [e["prompt"] for e in retention_sets.load("mmlu")[:overlap_n]]
        k = int(bcfg["num_experts_per_tok"])
        out = {tgt: routing_overlap(model, tok, prompts, k, int(ecfg.get("router_stats_batch_size", 4)), device)
               for tgt, prompts in sets.items()}
        _dump(ov_path, {**common, "top_k": k, "overlap_n": overlap_n, "targets": out,
                        "time_s": round(time.time() - t0, 1)})
        log.info("%s %s overlap %s (%.0fs)", backbone, name,
                 {t: round(v["overlap_mean"], 4) for t, v in out.items()}, time.time() - t0)


if __name__ == "__main__":
    fire.Fire(main)
