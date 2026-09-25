"""GSM8K eval loader (generative).

Returns a list of {"prompt", "gold"} where gold is the normalized final number.
Zero-shot, matching the MATH fine-tuning surface form (Question: .. / Answer:).
"""
from __future__ import annotations

from datasets import load_dataset

from .common import extract_final_number

EVAL_KEY = "gsm8k"
KIND = "generative"


def load():
    dataset = None
    last_err = None
    for name, cfg in [("gsm8k", "main"), ("openai/gsm8k", "main")]:
        try:
            dataset = load_dataset(name, cfg)
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
    if dataset is None:
        raise RuntimeError("Failed to load GSM8K: {}".format(last_err))

    split = "test" if "test" in dataset else next(iter(dataset.keys()))
    examples = []
    for ex in dataset[split]:
        question = ex["question"]
        gold_field = ex["answer"]
        gold = extract_final_number(gold_field.split("####")[-1])
        examples.append({
            "prompt": "Question: {}\nAnswer:".format(question),
            "gold": gold,
        })
    return examples
