"""ARC-Challenge eval loader (multiple choice, log-prob scoring)."""
from __future__ import annotations

from datasets import load_dataset

from .common import build_mcq_prompt, normalize_choices

EVAL_KEY = "arc_challenge"
KIND = "mcq"


def load():
    dataset = None
    last_err = None
    for name in ["ai2_arc", "allenai/ai2_arc"]:
        try:
            dataset = load_dataset(name, "ARC-Challenge")
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
    if dataset is None:
        raise RuntimeError("Failed to load ARC-Challenge: {}".format(last_err))

    split = "test" if "test" in dataset else next(iter(dataset.keys()))
    examples = []
    for ex in dataset[split]:
        options, gold_index = normalize_choices(ex["choices"], ex["answerKey"])
        examples.append({
            "prompt": build_mcq_prompt(ex["question"], options),
            "num_options": len(options),
            "gold_index": gold_index,
        })
    return examples
