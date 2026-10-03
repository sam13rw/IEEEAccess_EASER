"""ARC-Challenge eval loader (multiple choice, log-prob scoring)."""
from __future__ import annotations

from datasets import load_dataset

from .common import build_mcq_prompt, get_rows, normalize_choices

EVAL_KEY = "arc_challenge"
KIND = "mcq"


def load(split: str = "test"):
    examples = []
    for ex in get_rows(EVAL_KEY, split):
        options, gold_index = normalize_choices(ex["choices"], ex["answerKey"])
        examples.append({
            "prompt": build_mcq_prompt(ex["question"], options),
            "num_options": len(options),
            "gold_index": gold_index,
        })
    return examples
