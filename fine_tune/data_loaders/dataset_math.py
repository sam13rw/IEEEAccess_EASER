"""Hendrycks MATH (algebra) fine-tuning loader.

Format:  Question: {problem}\nAnswer: {solution}\n#### {final_answer}
"""
from __future__ import annotations

import re

from datasets import load_dataset

from .common import train_rows, tokenize_causal

DATASET_KEY = "math"


def _last_boxed(text: str) -> str:
    """Brace-balanced extraction of the last \\boxed{...} span.

    A naive `\\boxed\{([^}]*)\}` regex stops at the FIRST '}', which truncates any
    answer containing nested braces (e.g. \\boxed{\\frac{1}{4}} -> "\\frac{1"). That
    silently corrupts the '#### <final>' supervision target for a large share of
    algebra answers (fractions, exponents, coordinates, ...). This walks brace depth
    instead, so nested braces are handled correctly.
    """
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return ""
    i, depth = idx + len(r"\boxed{"), 1
    start = i
    while i < len(text) and depth > 0:
        depth += 1 if text[i] == "{" else -1 if text[i] == "}" else 0
        i += 1
    return text[start : i - 1].strip() if depth == 0 else ""


def _final_answer(text: str) -> str:
    if not text:
        return ""
    boxed = _last_boxed(text)
    if boxed:
        return boxed
    nums = re.findall(r"[-+]?\d+(?:/\d+)?(?:\.\d+)?", text)
    return nums[-1] if nums else ""


def load(tokenizer, max_seq_length: int, max_train_samples: int = None, seed: int = None):
    dataset = load_dataset("EleutherAI/hendrycks_math", "algebra")
    train_split = train_rows(dataset, DATASET_KEY)

    def preprocess(examples):
        problems = examples.get("problem", [])
        solutions = examples.get("solution", [])
        texts = []
        prompts = []
        for p, s in zip(problems, solutions):
            final = _final_answer(s or "")
            tail = ("\n#### " + final) if final else "\n####"
            prompt = "Question: {}".format(p or "")
            texts.append("{}\nAnswer: {}{}".format(prompt, s or "", tail))
            prompts.append(prompt)
        return tokenize_causal(tokenizer, texts, max_seq_length, prompts=prompts)

    return {"train": train_split.map(
        preprocess, batched=True, remove_columns=train_split.column_names,
        desc="Tokenizing MATH",
    )}
