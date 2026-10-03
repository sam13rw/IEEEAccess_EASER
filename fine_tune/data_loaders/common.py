"""Shared helpers for fine-tuning dataset loaders.

Prompt formats here MUST stay in sync with eval/eval_datasets/* so the model is
scored on the same surface form it was trained on.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def train_rows(dataset, dataset_key: str):
    """Return the FIXED training rows for a dataset (see repo-root splits.py).

    The subset is chosen once with ``splits.split_seed`` and shared by every method,
    configuration and training seed; official validation/test rows are never included,
    and for datasets without an official validation split the carved validation rows
    are excluded here.
    """
    import os
    import sys

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.insert(0, root)
    from splits import select_rows  # noqa: PLC0415

    rows = select_rows(dataset, dataset_key, "train")
    print("Fixed train split for {}: {} rows".format(dataset_key, len(rows)))
    return rows


def build_mcq_prompt(question: str, options: List[str], article: Optional[str] = None) -> str:
    """Build a multiple-choice prompt ending in 'Answer:' (no trailing space)."""
    lines = []
    if article:
        lines.append("Article: " + article.strip())
    lines.append("Question: " + (question or "").strip())
    for i, opt in enumerate(options):
        lines.append("{}. {}".format(LETTERS[i], str(opt).strip()))
    lines.append("Answer:")
    return "\n".join(lines)


def normalize_choices(choices_field, answer_key) -> Tuple[List[str], int]:
    """Return (options_text_list, gold_index) for ARC/OpenBookQA-style 'choices' dicts.

    Handles answer keys that are letters ('A'..) or numbers ('1'..).
    """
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


def tokenize_causal(
    tokenizer,
    texts: List[str],
    max_seq_length: int,
    prompts: Optional[List[str]] = None,
) -> dict:
    """Tokenize WITHOUT padding (see pad_collate); mask the prompt prefix with -100.

    When *prompts* is provided (same length as *texts*), every token that belongs to
    the prompt prefix is also masked as -100, so only the completion tokens contribute
    to the cross-entropy loss.  This is critical for MCQ tasks (where only the answer
    letter should be supervised) and for generative tasks (where the question context
    should not drive the gradient).

    The masking boundary is derived by tokenizing each prompt without special tokens
    and counting its tokens.  A leading BOS token prepended by the full-text tokenizer
    is detected automatically and excluded from the prompt region.
    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_seq_length,
        padding=False,
    )

    if prompts is None:
        enc["labels"] = [list(ids) for ids in enc["input_ids"]]
        return enc

    # Tokenize each prompt without special tokens to count its raw token length.
    # We then account for any single leading BOS that the full tokenizer prepends.
    p_enc = tokenizer(
        prompts,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_length,
    )
    bos_id = tokenizer.bos_token_id
    bos_offset = int(
        bos_id is not None
        and len(enc["input_ids"]) > 0
        and len(enc["input_ids"][0]) > 0
        and enc["input_ids"][0][0] == bos_id
    )

    labels = []
    for full_ids, p_ids in zip(enc["input_ids"], p_enc["input_ids"]):
        prompt_len = bos_offset + len(p_ids)
        row = [-100 if i < prompt_len else tok for i, tok in enumerate(full_ids)]
        labels.append(row)
    enc["labels"] = labels
    return enc


def make_pad_collate(pad_id: int):
    """Right-pad each batch only to its longest sequence (dynamic padding).

    Padding every row to max_seq_length (512/1024) made an ARC batch ~8x longer than
    its content (mean ~62 tokens); padded positions are masked from CE (-100) and from
    every router statistic (attention_mask), so dynamic padding changes no objective,
    only the wasted compute.
    """
    import torch  # noqa: PLC0415

    def collate(features):
        n = max(len(f["input_ids"]) for f in features)
        ids = torch.full((len(features), n), int(pad_id), dtype=torch.long)
        attn = torch.zeros((len(features), n), dtype=torch.long)
        labels = torch.full((len(features), n), -100, dtype=torch.long)
        for r, f in enumerate(features):
            L = len(f["input_ids"])
            ids[r, :L] = torch.as_tensor(f["input_ids"], dtype=torch.long)
            attn[r, :L] = 1
            labels[r, :L] = torch.as_tensor(f["labels"], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": attn, "labels": labels}

    return collate
