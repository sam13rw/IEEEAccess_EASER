"""Shared helpers for fine-tuning dataset loaders.

Prompt formats here MUST stay in sync with eval/eval_datasets/* so the model is
scored on the same surface form it was trained on.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]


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
    """Tokenize to fixed length; mask pad tokens (and optionally the prompt prefix) with -100.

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
        padding="max_length",
    )

    if prompts is None:
        enc["labels"] = [
            [(-100 if tok == pad_id else tok) for tok in ids] for ids in enc["input_ids"]
        ]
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
        row = [
            -100 if (i < prompt_len or tok == pad_id) else tok
            for i, tok in enumerate(full_ids)
        ]
        labels.append(row)
    enc["labels"] = labels
    return enc
