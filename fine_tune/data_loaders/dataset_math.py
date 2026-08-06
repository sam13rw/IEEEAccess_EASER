"""Hendrycks MATH (algebra) fine-tuning loader.

Format:  Question: {problem}\nAnswer: {solution}\n#### {final_answer}
"""
from __future__ import annotations

import re

from datasets import load_dataset

from .common import tokenize_causal

DATASET_KEY = "math"


def _final_answer(text: str) -> str:
    if not text:
        return ""
    # Find the last \boxed{...} with proper brace balancing so nested braces
    # like \boxed{\frac{1}{2}} are captured in full (not truncated at the first }).
    starts = [m.end() for m in re.finditer(r"\\boxed\{", text)]
    if starts:
        start = starts[-1]
        depth = 1
        end = start
        while end < len(text) and depth > 0:
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
            end += 1
        return text[start : end - 1].strip()
    nums = re.findall(r"[-+]?\d+(?:/\d+)?(?:\.\d+)?", text)
    return nums[-1] if nums else ""


def load(tokenizer, max_seq_length: int):
    dataset = load_dataset("EleutherAI/hendrycks_math", "algebra")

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

    return dataset.map(
        preprocess, batched=True, remove_columns=dataset["train"].column_names,
        desc="Tokenizing MATH",
    )
