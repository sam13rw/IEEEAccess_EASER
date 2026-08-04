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
    """Pull the last number out of a string (for GSM8K answer matching)."""
    if not text:
        return None
    cleaned = text.replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return None
    val = nums[-1]
    # normalize trailing '.0'
    try:
        f = float(val)
        if f.is_integer():
            return str(int(f))
        return str(f)
    except ValueError:
        return val
