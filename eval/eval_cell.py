"""Evaluate ONE model on one or more (eval_dataset, split) targets in a single process.

A model is either the base backbone (condition "base") or a fine-tuned adapter from
fine_tune/runs/<stage>/<backbone>/<ft>/<loss>/<config_id>/seed<seed>. Each target writes
one JSON with point metrics, bootstrap CIs, per-example outputs (needed for paired
tests and reliability diagrams), router statistics (test targets), and provenance.

Splits: 'val' (official validation or fixed carved slice, used for selection) and
'test' (reporting only). See repo-root splits.py.

Example:
    CUDA_VISIBLE_DEVICES=0 python eval_cell.py --backbone qwen --condition dipen_anchor \
        --fine_tune_dataset arc_easy --config_id lam0.01 --seed 100 --stage smoke \
        --targets arc_easy:val,arc_challenge:val,arc_challenge:test
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time

import fire
import numpy as np
import torch
import transformers
from rich.logging import RichHandler

from eval_datasets import get_eval_module
from eval_datasets.common import extract_final_number
from metrics import accuracy, bootstrap_cis, brier, expected_calibration_error
from model_utils import load_for_eval
from router_hooks import RouterStatsCollector
from scoring import generate_gsm8k_batch, score_mcq_batch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_CONFIG = os.path.join(ROOT, "experiment_config.json")
RUNS_ROOT = os.path.join(ROOT, "fine_tune", "runs")
RESULTS_ROOT = os.path.join(HERE, "results")
CONDITIONS = ("base", "ce", "switch", "dipen_uniform", "dipen_anchor", "dipen_token",
              "kl_anchor", "l2_anchor", "l2sp_router", "distill", "frozen_router",
              "klrev_anchor")

logging.basicConfig(level=logging.INFO, format="%(message)s", datefmt="[%X]",
                    handlers=[RichHandler(rich_tracebacks=True, markup=True)])
log = logging.getLogger("eval")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _code_hash() -> str:
    h = hashlib.sha256()
    for f in ("eval_cell.py", "scoring.py", "metrics.py", "router_hooks.py"):
        with open(os.path.join(HERE, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def result_path(stage, backbone, split, eval_ds, condition, ft, cid, seed, debug=False):
    root = RESULTS_ROOT + ("_debug" if debug else "")
    if condition == "base":
        return os.path.join(root, "base", backbone, split, eval_ds, "base.json")
    return os.path.join(root, stage, backbone, split, eval_ds,
                        "{}__ft-{}__{}__seed{}.json".format(condition, ft, cid, seed))


def _parse_targets(targets):
    if isinstance(targets, (list, tuple)):
        items = list(targets)
    else:
        items = [t for t in str(targets).split(",") if t]
    out = []
    for t in items:
        ds, _, split = t.partition(":")
        split = split or "test"
        if split not in ("val", "test"):
            raise ValueError("bad split in target {}".format(t))
        out.append((ds, split))
    return out


def evaluate_target(model, tokenizer, module, split, ecfg, top_k, device, router_stats, limit=None):
    examples = module.load(split)
    if limit:
        examples = examples[:limit]
    per = {"correct": [], "conf": [], "brier": [], "pred": [], "gold": []}
    if module.KIND == "mcq":
        bs = int(ecfg["mcq_batch_size"].get(module.EVAL_KEY, ecfg["mcq_batch_size"]["default"]))
        per["probs"] = []
        for s in range(0, len(examples), bs):
            batch = examples[s:s + bs]
            probs_list = score_mcq_batch(model, tokenizer, [e["prompt"] for e in batch],
                                         [e["num_options"] for e in batch], device)
            for ex, probs in zip(batch, probs_list):
                gold = int(ex["gold_index"])
                pred = int(np.argmax(probs))
                onehot = np.zeros_like(probs)
                onehot[gold] = 1.0
                per["correct"].append(1.0 if pred == gold else 0.0)
                per["conf"].append(float(probs[pred]))
                per["brier"].append(float(np.sum((probs - onehot) ** 2)))
                per["pred"].append(pred)
                per["gold"].append(gold)
                per["probs"].append([round(float(x), 6) for x in probs])
    else:
        max_new = int(ecfg["gsm8k_max_new_tokens"])
        gbs = int(ecfg.get("gsm8k_batch_size", 1))
        for s in range(0, len(examples), gbs):
            batch = examples[s:s + gbs]
            texts, confs = generate_gsm8k_batch(model, tokenizer, [e["prompt"] for e in batch], max_new, device)
            for ex, text, conf in zip(batch, texts, confs):
                pred = extract_final_number(text)
                correct = 1.0 if (pred is not None and ex["gold"] is not None and pred == ex["gold"]) else 0.0
                per["correct"].append(correct)
                per["conf"].append(float(conf))
                per["brier"].append(float((conf - correct) ** 2))
                per["pred"].append(pred)
                per["gold"].append(ex["gold"])

    router = None
    if router_stats:
        rex = examples[: int(ecfg.get("router_stats_max_examples", 1000))]
        collector = RouterStatsCollector(model, top_k=int(top_k)).attach()
        prev = tokenizer.padding_side
        tokenizer.padding_side = "right"
        bs = int(ecfg.get("router_stats_batch_size", 4))
        # Routing is fully determined by the decoder body; skipping the LM head avoids the
        # [batch, seq, vocab] logits (DeepSeek upcasts them to fp32: 6+ GB on RACE).
        body = (model.get_base_model() if hasattr(model, "get_base_model") else model).model
        try:
            with torch.no_grad():
                for s in range(0, len(rex), bs):
                    enc = tokenizer([e["prompt"] for e in rex[s:s + bs]], return_tensors="pt",
                                    padding=True, truncation=True, max_length=1024).to(device)
                    collector.set_token_mask(enc["attention_mask"])
                    body(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        finally:
            tokenizer.padding_side = prev
            collector.set_token_mask(None)
        router = collector.compute()
        collector.detach()

    n_bins = int(ecfg["ece_bins"])
    point = {
        "accuracy": accuracy(per["correct"]),
        "ece": expected_calibration_error(per["conf"], per["correct"], n_bins),
        "brier": brier(per["brier"]),
    }
    cis = bootstrap_cis(per["conf"], per["correct"], per["brier"],
                        n_boot=int(ecfg["bootstrap_samples"]), ci=float(ecfg["bootstrap_ci"]),
                        n_bins=n_bins, seed=int(ecfg["decoding_seed"]))
    prompt_hash = _sha("\n".join(e["prompt"] for e in examples))
    return point, cis, per, router, len(examples), module.KIND, prompt_hash


def main(
    backbone: str,
    targets: str,
    condition: str,
    fine_tune_dataset: str = None,
    config_id: str = None,
    seed: int = None,
    stage: str = "smoke",
    config: str = DEFAULT_CONFIG,
    adapter: str = None,
    force: bool = False,
    debug_limit: int = None,
):
    if condition not in CONDITIONS:
        raise ValueError("condition must be one of {}".format(CONDITIONS))
    with open(config) as f:
        cfg = json.load(f)
    ecfg = cfg["evaluation"]
    bcfg = cfg["backbones"][backbone]
    debug = debug_limit is not None
    tlist = _parse_targets(targets)

    if condition != "base":
        if adapter is None:
            if not (fine_tune_dataset and config_id and seed is not None):
                raise ValueError("fine-tuned conditions need fine_tune_dataset, config_id, seed")
            adapter = os.path.join(RUNS_ROOT, stage, backbone, fine_tune_dataset, condition,
                                   config_id, "seed{}".format(seed))
        meta_path = os.path.join(adapter, "run_meta.json")
        with open(meta_path) as f:
            run_meta = json.load(f)
        if run_meta.get("status") != "completed":
            raise RuntimeError("adapter run not completed: {}".format(adapter))
    else:
        run_meta = None

    if condition != "base" and seed is not None and int(seed) == int(cfg["selection_seed"]):
        dropped = [t for t in tlist if t[1] == "test"]
        if dropped:
            log.info("selection-seed run: test targets are never evaluated, dropping %s", dropped)
        tlist = [t for t in tlist if t[1] != "test"]

    todo = []
    for ds, split in tlist:
        path = result_path(stage, backbone, split, ds, condition, fine_tune_dataset, config_id, seed, debug)
        if os.path.exists(path) and not force:
            log.info("exists, skipping: %s", path)
            continue
        todo.append((ds, split, path))
    if not todo:
        return

    random.seed(int(ecfg["decoding_seed"]))
    np.random.seed(int(ecfg["decoding_seed"]))
    torch.manual_seed(int(ecfg["decoding_seed"]))
    transformers.logging.set_verbosity_error()
    fast = bool(cfg["training"].get("fast_moe", False))
    if run_meta is not None and "fast_moe" in run_meta.get("recipe", {}):
        fast = bool(run_meta["recipe"]["fast_moe"])  # False for runs with adapted routed experts
    model, tokenizer = load_for_eval(bcfg["model_name"], adapter, fast_moe=fast)
    device = torch.device("cuda")
    top_k = int(bcfg["num_experts_per_tok"])

    for ds, split, path in todo:
        t0 = time.time()
        module = get_eval_module(ds)
        point, cis, per, router, n, kind, phash = evaluate_target(
            model, tokenizer, module, split, ecfg, top_k, device,
            router_stats=(split == "test"), limit=debug_limit,
        )
        result = {
            "backbone": backbone, "model_name": bcfg["model_name"], "eval_dataset": ds,
            "split": split, "condition": condition, "fine_tune_dataset": fine_tune_dataset,
            "config_id": config_id, "seed": seed, "stage": stage if condition != "base" else "base",
            "adapter_path": adapter, "n_examples": n, "kind": kind,
            "metrics": {**point, **cis},
            "per_example": per,
            "router": router,
            "provenance": {
                "prompt_hash": phash, "code_hash": _code_hash(),
                "evaluation_config_hash": _sha(json.dumps(ecfg, sort_keys=True)),
                "recipe_hash": run_meta.get("recipe_hash") if run_meta else None,
                "lam": run_meta.get("lam") if run_meta else None,
                "decoding": ecfg["decoding"], "debug_limit": debug_limit, "fast_moe": fast,
                "time_s": round(time.time() - t0, 1),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(result, f)
        os.replace(tmp, path)
        log.info("%s %s:%s acc=%.4f ece=%.4f brier=%.4f (%d ex, %.0fs)", condition, ds, split,
                 point["accuracy"], point["ece"], point["brier"], n, time.time() - t0)


if __name__ == "__main__":
    fire.Fire(main)
