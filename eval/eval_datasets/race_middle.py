"""RACE-middle eval loader (multiple choice, log-prob scoring)."""
from __future__ import annotations

from datasets import load_dataset

from .common import LETTERS, build_mcq_prompt

EVAL_KEY = "race_middle"
KIND = "mcq"
_CONFIG = "middle"


def load():
    dataset = load_dataset("ehovy/race", _CONFIG)
    split = "test" if "test" in dataset else next(iter(dataset.keys()))
    examples = []
    for ex in dataset[split]:
        options = list(ex["options"])
        gold = str(ex["answer"]).strip()
        gold_index = LETTERS.index(gold) if gold in LETTERS else 0
        examples.append({
            "prompt": build_mcq_prompt(ex["question"], options, article=ex["article"]),
            "num_options": len(options),
            "gold_index": gold_index,
        })
    return examples
