"""Eval dataset registry.

MCQ loaders return list of {prompt, num_options, gold_index}.
Generative loaders return list of {prompt, gold}.
Each module exposes KIND in {"mcq", "generative"}.
"""
from __future__ import annotations

from . import arc_challenge, arc_easy, gsm8k, race_high, race_middle

EVAL_LOADERS = {
    "gsm8k": gsm8k,
    "race_middle": race_middle,
    "race_high": race_high,
    "arc_easy": arc_easy,
    "arc_challenge": arc_challenge,
}


def get_eval_module(name: str):
    if name not in EVAL_LOADERS:
        raise KeyError(
            "Unknown eval dataset '{}'. Available: {}".format(
                name, ", ".join(sorted(EVAL_LOADERS))
            )
        )
    return EVAL_LOADERS[name]
