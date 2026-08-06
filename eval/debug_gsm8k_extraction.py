"""Diagnostic: inspect GSM8K generation + answer extraction on the fine-tuned model.

Run with:
    CUDA_VISIBLE_DEVICES=0 python debug_gsm8k_extraction.py \
        --adapter /path/to/adapter --limit 20
"""
from __future__ import annotations

import json
import os
import sys
import re

import fire
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from eval_datasets import get_eval_module
from eval_datasets.common import extract_final_number
from model_utils import load_for_eval
from scoring import generate_gsm8k_batch


DEFAULT_CONFIG = os.path.join(ROOT, "experiment_config.json")


def main(
    adapter: str = os.path.join(
        ROOT, "fine_tune", "runs", "deepseekmoe", "math", "ce", "seed40"
    ),
    backbone: str = "deepseekmoe",
    config: str = DEFAULT_CONFIG,
    limit: int = 20,
    batch_size: int = 4,
):
    with open(config) as f:
        cfg = json.load(f)

    model_name = cfg["backbones"][backbone]["model_name"]
    max_new = int(cfg["evaluation"]["gsm8k_max_new_tokens"])

    print(f"=== Loading model: {model_name}")
    print(f"=== Adapter: {adapter}")
    model, tokenizer = load_for_eval(model_name, adapter)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    module = get_eval_module("gsm8k")
    examples = module.load()[:limit]
    print(f"=== Loaded {len(examples)} GSM8K examples")
    print(f"=== max_new_tokens = {max_new}")
    print()

    # Counters
    n_correct = 0
    n_extraction_fail = 0
    n_gold_none = 0
    n_empty_gen = 0
    n_wrong_number = 0

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        texts, confs = generate_gsm8k_batch(
            model, tokenizer, [ex["prompt"] for ex in batch], max_new, device
        )

        for i, (ex, text, conf) in enumerate(zip(batch, texts, confs)):
            idx = start + i
            pred_num = extract_final_number(text)
            gold = ex["gold"]

            correct = (
                pred_num is not None
                and gold is not None
                and pred_num == gold
            )
            if correct:
                n_correct += 1

            # Classify failure
            if gold is None:
                n_gold_none += 1
            elif not text.strip():
                n_empty_gen += 1
            elif pred_num is None:
                n_extraction_fail += 1
            elif pred_num != gold:
                n_wrong_number += 1

            # Print details
            print(f"--- Example {idx} ---")
            print(f"  PROMPT (last 80 chars): ...{ex['prompt'][-80:]}")
            print(f"  GOLD: {gold!r}")
            print(f"  GEN TEXT ({len(text)} chars): {text[:300]!r}")
            if len(text) > 300:
                print(f"           ...{text[-100:]!r}")
            print(f"  EXTRACTED PRED: {pred_num!r}")
            print(f"  CONFIDENCE: {conf:.4f}")
            print(f"  CORRECT: {correct}")

            # Check if model outputs #### pattern (MATH-style)
            has_hashmarks = "####" in text
            print(f"  HAS '####': {has_hashmarks}")

            # Check what numbers are in the output
            cleaned = text.replace(",", "")
            all_nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
            if all_nums:
                print(f"  ALL NUMBERS FOUND: {all_nums[-5:]}")  # last 5
            else:
                print(f"  ALL NUMBERS FOUND: (none)")
            print()

    total = len(examples)
    print("=" * 60)
    print(f"SUMMARY ({total} examples):")
    print(f"  Correct:           {n_correct}/{total} ({n_correct/total*100:.1f}%)")
    print(f"  Wrong number:      {n_wrong_number}/{total}")
    print(f"  Extraction failed: {n_extraction_fail}/{total} (pred_num=None but text had content)")
    print(f"  Empty generation:  {n_empty_gen}/{total}")
    print(f"  Gold is None:      {n_gold_none}/{total}")
    print()

    # Also test extract_final_number on some known MATH-style outputs
    print("=" * 60)
    print("UNIT TESTS for extract_final_number:")
    test_cases = [
        ("The answer is 42", "42"),
        ("#### 42", "42"),
        ("blah blah\n#### 42\n", "42"),
        ("$\\boxed{42}$", "42"),
        ("The answer is $\\frac{3}{4}$", "4"),  # will it grab 4?
        ("x = -7", "-7"),
        ("answer: 1,234", "1234"),
        ("No numbers here", None),
        ("", None),
        ("The answer is 3.14", "3.14"),
        ("Result: 100.0", "100"),  # should normalize to int
    ]
    for text_in, expected in test_cases:
        got = extract_final_number(text_in)
        status = "✓" if got == expected else "✗"
        print(f"  {status} extract_final_number({text_in!r}) = {got!r} (expected {expected!r})")


if __name__ == "__main__":
    fire.Fire(main)
