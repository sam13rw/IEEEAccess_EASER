"""GSM8K eval loader (generative).

Returns a list of {"prompt", "gold"} where gold is the normalized final number.
Zero-shot, matching the MATH fine-tuning surface form (Question: .. / Answer:).
"""
from __future__ import annotations

from datasets import load_dataset

from .common import extract_final_number, get_rows

EVAL_KEY = "gsm8k"
KIND = "generative"


def load(split: str = "test"):
    examples = []
    for ex in get_rows(EVAL_KEY, split):
        gold = extract_final_number(ex["answer"].split("####")[-1])
        examples.append({
            "prompt": "Question: {}\nAnswer:".format(ex["question"]),
            "gold": gold,
        })
    return examples
