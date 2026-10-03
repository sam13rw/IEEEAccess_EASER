"""Shared helpers for eval dataset loaders.

Prompt formats MUST match fine_tune/datasets/common.py so the fine-tuned model is
scored on the surface form it was trained on.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def build_mcq_prompt(question: str, options: List[str], article: Optional[str] = None) -> str:
    lines = []
    if article:
        lines.append("Article: " + article.strip())
    lines.append("Question: " + (question or "").strip())
    for i, opt in enumerate(options):
        lines.append("{}. {}".format(LETTERS[i], str(opt).strip()))
    lines.append("Answer:")
    return "\n".join(lines)


def normalize_choices(choices_field, answer_key) -> Tuple[List[str], int]:
    texts = list(choices_field.get("text", []) or [])
    labels = [str(x).strip() for x in (choices_field.get("label", []) or [])]
    key = str(answer_key).strip()
    if key in labels:
        gold_index = labels.index(key)
    elif key in LETTERS:
        gold_index = LETTERS.index(key)
    elif key.isdigit() and 1 <= int(key) <= len(texts):
        gold_index = int(key) - 1
    else:
        gold_index = 0
    return texts, gold_index


def extract_final_number(text: str) -> Optional[str]:
    """Pull the answer number out of a string (for GSM8K answer matching).

    Anchors to the FIRST number right after the FIRST '####' marker when present.
    Greedy GSM8K generation routinely degenerates into repetition/looping after the
    real answer (confirmed via scripts/inspect_gsm8k_generations.py: 19/20 sampled
    generations ran to the token cap), during which the "last number in the text"
    can drift to an unrelated escalating/cycling value or a mid-token-truncated
    fragment. Falls back to "last number in the whole string" when no marker is
    present (used for GSM8K gold parsing, which is pre-sliced to start right after
    the dataset's single '####').
    """
    if not text:
        return None
    marker = text.find("####")
    window = text[marker : marker + 200] if marker != -1 else text
    cleaned = window.replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return None
    val = nums[0] if marker != -1 else nums[-1]
    # normalize trailing '.0'
    try:
        f = float(val)
        if f.is_integer():
            return str(int(f))
        return str(f)
    except ValueError:
        return val


def get_rows(dataset_key: str, split: str = "test"):
    """Rows of the shared fixed split (repo-root splits.py): 'val' or 'test'.

    'val' is the official validation split (capped) or, for datasets without one
    (GSM8K, MATH), a fixed slice carved from the train split that no fine-tuning run
    ever sees. 'test' is only read for final reporting.
    """
    import os
    import sys

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.insert(0, root)
    from splits import load_hf, select_rows  # noqa: PLC0415

    if split not in ("val", "test"):
        raise ValueError("eval split must be 'val' or 'test', got {}".format(split))
    return select_rows(load_hf(dataset_key), dataset_key, split)
