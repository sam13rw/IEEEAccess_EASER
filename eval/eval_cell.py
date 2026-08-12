"""Evaluate ONE model on ONE eval dataset -> one results JSON ("a cell").

A cell is identified by (backbone, eval_dataset, condition, fine_tune_dataset, seed):
  - condition "base": the un-fine-tuned backbone (retention baseline; no adapter, no seed)
  - condition "ce"/"proposed": a fine-tuned adapter from fine_tune/runs/...

Outputs deterministic accuracy + ECE + Brier (with bootstrap CIs) and per-layer router
entropy/CV captured during an eval-domain forward pass.

Example:
    CUDA_VISIBLE_DEVICES=0 python eval_cell.py --backbone qwen --eval_dataset arc_challenge \
        --condition proposed --fine_tune_dataset arc_easy --seed 40
    CUDA_VISIBLE_DEVICES=0 python eval_cell.py --backbone qwen --eval_dataset arc_challenge \
        --condition base
"""
from __future__ import annotations

import json
import logging
import os
import random

import fire
import numpy as np
import torch
import transformers
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from eval_datasets import get_eval_module
from eval_datasets.common import extract_final_number
from metrics import accuracy, bootstrap_cis, brier, expected_calibration_error
from model_utils import load_for_eval
from router_hooks import RouterStatsCollector
from scoring import generate_gsm8k_batch, score_mcq_batch

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(os.path.dirname(HERE), "experiment_config.json")
DEFAULT_RUNS_ROOT = os.path.join(os.path.dirname(HERE), "fine_tune", "runs")

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)],
)
log = logging.getLogger("eval")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _resolve_adapter(condition, backbone, fine_tune_dataset, seed, runs_root, adapter):
    if condition == "base":
        return None
    if adapter:
        return adapter
    if not fine_tune_dataset or seed is None:
        raise ValueError("ce/proposed conditions require fine_tune_dataset and seed")
    exact = os.path.join(runs_root, backbone, fine_tune_dataset, condition, "seed{}".format(seed))
    if os.path.isdir(exact):
        return exact
    base_dir = os.path.join(runs_root, backbone, fine_tune_dataset, condition)
    if os.path.isdir(base_dir):
        prefix = "seed{}_".format(seed)
        matches = [
            os.path.join(base_dir, d)
            for d in os.listdir(base_dir)
            if d.startswith(prefix) and os.path.isdir(os.path.join(base_dir, d))
        ]
        if len(matches) == 1:
            return matches[0]
        elif len(matches) > 1:
            matches.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            return matches[0]
    return exact


def main(
    backbone: str,
    eval_dataset: str,
    condition: str,
    fine_tune_dataset: str = None,
    seed: int = None,
    config: str = DEFAULT_CONFIG,
    runs_root: str = DEFAULT_RUNS_ROOT,
    adapter: str = None,
    output_root: str = os.path.join(HERE, "results"),
    limit: int = None,
    batch_size: int = 2,
):
    """Evaluate one (model, eval_dataset) cell.

    Args:
        backbone:           Key in experiment_config.json backbones (e.g. qwen, huihui, deepseekmoe).
        eval_dataset:       Eval dataset key (e.g. arc_challenge, gsm8k).
        condition:          'base', 'ce', or 'proposed'.
        fine_tune_dataset:  Fine-tune dataset key (required for ce/proposed).
        seed:               Experimental seed (required for ce/proposed).
        config:             Path to experiment_config.json.
        runs_root:          Root of fine_tune/runs adapter outputs.
        adapter:            Explicit adapter path (overrides runs_root lookup).
        output_root:        Root directory for result JSONs.
        limit:              Cap number of examples (debug only).
        batch_size:         Number of dataset rows scored per forward pass (>=1).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if condition not in ("base", "ce", "proposed"):
        raise ValueError("condition must be 'base', 'ce', or 'proposed'")

    with open(config) as f:
        cfg = json.load(f)

    model_name = cfg["backbones"][backbone]["model_name"]
    ecfg = cfg["evaluation"]
    decoding_seed = int(ecfg["decoding_seed"])
    set_seed(decoding_seed)

    adapter_path = _resolve_adapter(condition, backbone, fine_tune_dataset, seed, runs_root, adapter)
    if adapter_path and not os.path.isdir(adapter_path):
        raise FileNotFoundError("Adapter not found: {}".format(adapter_path))

    log.info("Loading model [bold]%s[/bold]  adapter=%s", model_name, adapter_path)
    model, tokenizer = load_for_eval(model_name, adapter_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    module = get_eval_module(eval_dataset)
    if module.KIND == "generative":
        num_shots = int(ecfg.get("gsm8k_num_shots", 8))
        examples = module.load(num_shots=num_shots)
        log.info("GSM8K using %d-shot Chain-of-Thought prompting", num_shots)
    else:
        examples = module.load()
    if limit:
        examples = examples[:limit]
    log.info(
        "Eval dataset [bold]%s[/bold]: %d examples  kind=%s",
        eval_dataset, len(examples), module.KIND,
    )

    # Silence transformers generation warnings so they don't break the rich progress bar.
    transformers.logging.set_verbosity_error()

    conf_arr, correct_arr, brier_arr = [], [], []

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("• elapsed="),
        TimeElapsedColumn(),
        TextColumn("• ETA="),
        TimeRemainingColumn(),
        TextColumn("• acc=[green]{task.fields[acc]:.3f}[/green]"),
        # DeepSeek GSM8K batches often take longer than Rich's default 30-second
        # speed window. Keep enough completed batches to calculate a stable ETA.
        speed_estimate_period=3600.0,
    ) as progress:
        if module.KIND == "mcq":
            task = progress.add_task("Scoring MCQ", total=len(examples), acc=0.0)
            for start in range(0, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                probs_list = score_mcq_batch(
                    model, tokenizer,
                    [ex["prompt"] for ex in batch],
                    [ex["num_options"] for ex in batch],
                    device,
                )
                for ex, probs in zip(batch, probs_list):
                    gold = ex["gold_index"]
                    pred = int(np.argmax(probs))
                    onehot = np.zeros_like(probs)
                    onehot[gold] = 1.0
                    conf_arr.append(float(probs[pred]))
                    correct_arr.append(1.0 if pred == gold else 0.0)
                    brier_arr.append(float(np.sum((probs - onehot) ** 2)))
                running_acc = float(np.mean(correct_arr))
                progress.update(task, advance=len(batch), acc=running_acc)
        else:  # generative (GSM8K)
            max_new = int(ecfg["gsm8k_max_new_tokens"])
            task = progress.add_task("Generating (GSM8K)", total=len(examples), acc=0.0)
            for start in range(0, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                texts, confs = generate_gsm8k_batch(
                    model, tokenizer, [ex["prompt"] for ex in batch], max_new, device
                )
                for ex, text, conf in zip(batch, texts, confs):
                    pred_num = extract_final_number(text)
                    gold = ex["gold"]
                    correct = 1.0 if (pred_num is not None and gold is not None and pred_num == gold) else 0.0
                    conf_arr.append(float(conf))
                    correct_arr.append(correct)
                    brier_arr.append(float((conf - correct) ** 2))
                running_acc = float(np.mean(correct_arr))
                progress.update(task, advance=len(batch), acc=running_acc)

        router_max = int(ecfg.get("router_stats_max_examples", 1000))
        router_examples = examples[:router_max]
        router_task = progress.add_task("Router stats", total=len(router_examples), acc=0.0)
        collector = RouterStatsCollector(model).attach()
        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            with torch.no_grad():
                for start in range(0, len(router_examples), batch_size):
                    batch = router_examples[start : start + batch_size]
                    enc = tokenizer(
                        [ex["prompt"] for ex in batch],
                        return_tensors="pt", padding=True, truncation=True, max_length=1024,
                    ).to(device)
                    collector.set_token_mask(enc["attention_mask"])
                    model(**enc)
                    progress.update(router_task, advance=len(batch))
        finally:
            tokenizer.padding_side = prev_side
            collector.set_token_mask(None)
        router = collector.compute()
        collector.detach()

    n_bins = int(ecfg["ece_bins"])
    point = {
        "accuracy": accuracy(correct_arr),
        "ece": expected_calibration_error(conf_arr, correct_arr, n_bins),
        "brier": brier(brier_arr),
    }
    cis = bootstrap_cis(
        conf_arr, correct_arr, brier_arr,
        n_boot=int(ecfg["bootstrap_samples"]), ci=float(ecfg["bootstrap_ci"]),
        n_bins=n_bins, seed=decoding_seed,
    )

    result = {
        "backbone": backbone,
        "model_name": model_name,
        "eval_dataset": eval_dataset,
        "condition": condition,
        "fine_tune_dataset": fine_tune_dataset,
        "seed": seed,
        "decoding_seed": decoding_seed,
        "adapter_path": adapter_path,
        "n_examples": len(examples),
        "metrics": {**point, **cis},
        "router": router,
    }

    out_dir = os.path.join(output_root, backbone, eval_dataset)
    os.makedirs(out_dir, exist_ok=True)
    fname = "base.json" if condition == "base" else \
        "{}__ft-{}__seed{}.json".format(condition, fine_tune_dataset, seed)
    out_path = os.path.join(out_dir, fname)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    log.info("Wrote [bold]%s[/bold]", out_path)
    log.info(
        "  acc=[green]%.4f[/green]  ece=%.4f  brier=%.4f",
        point["accuracy"], point["ece"], point["brier"],
    )


if __name__ == "__main__":
    fire.Fire(main)
