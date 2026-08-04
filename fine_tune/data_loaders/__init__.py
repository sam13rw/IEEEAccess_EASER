"""Fine-tuning dataset registry.

Each loader has signature: load(tokenizer, max_seq_length) -> DatasetDict with a 'train'
split whose columns are input_ids, attention_mask, labels.
"""
from __future__ import annotations

from . import (
    dataset_arc_challenge,
    dataset_arc_easy,
    dataset_boolq,
    dataset_math,
    dataset_openbookqa,
    dataset_race_high,
    dataset_race_middle,
)

FINE_TUNE_LOADERS = {
    "math": dataset_math.load,
    "boolq": dataset_boolq.load,
    "openbookqa": dataset_openbookqa.load,
    "arc_easy": dataset_arc_easy.load,
    "arc_challenge": dataset_arc_challenge.load,
    "race_middle": dataset_race_middle.load,
    "race_high": dataset_race_high.load,
}


def get_loader(name: str):
    if name not in FINE_TUNE_LOADERS:
        raise KeyError(
            "Unknown fine-tune dataset '{}'. Available: {}".format(
                name, ", ".join(sorted(FINE_TUNE_LOADERS))
            )
        )
    return FINE_TUNE_LOADERS[name]
