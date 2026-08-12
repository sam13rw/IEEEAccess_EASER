"""GSM8K eval loader (generative).

Returns a list of {"prompt", "gold"} where gold is the normalized final number.
Supports configurable few-shot Chain-of-Thought prompting (default 8-shot)
to match standard evaluation protocols (OpenCompass / DeepSeek paper).

The few-shot exemplars are drawn from the GSM8K *training* split so they never
overlap with the test examples.  The surface form intentionally matches the
MATH fine-tuning format (``Question: .. / Answer: .. / #### {number}``).
"""
from __future__ import annotations

import re

from datasets import load_dataset

from .common import extract_final_number

EVAL_KEY = "gsm8k"
KIND = "generative"

# Fixed indices into the GSM8K training split, chosen to give a diverse mix of
# difficulty levels and arithmetic operations.  Using fixed indices ensures
# reproducibility across runs.
_EXEMPLAR_INDICES = [0, 1, 2, 3, 4, 5, 6, 7]


def _strip_calculator(text: str) -> str:
    """Remove ``<<expr=val>>`` calculator annotations from GSM8K answers."""
    return re.sub(r"<<[^>]*>>", "", text)


def _build_fewshot_prefix(dataset, num_shots: int) -> str:
    """Build a few-shot CoT prefix from GSM8K training examples.

    Each exemplar is formatted as::

        Question: {question}
        Answer: {step-by-step reasoning}
        #### {final_number}

    This matches the MATH fine-tuning surface form so the model sees a
    consistent prompt structure at both training and evaluation time.
    """
    if num_shots <= 0:
        return ""

    train_split = "train" if "train" in dataset else next(iter(dataset.keys()))
    train_data = dataset[train_split]

    # Use fixed indices, cycling if num_shots > len(_EXEMPLAR_INDICES)
    indices = []
    for i in range(num_shots):
        indices.append(_EXEMPLAR_INDICES[i % len(_EXEMPLAR_INDICES)])

    parts = []
    for idx in indices:
        if idx >= len(train_data):
            break
        ex = train_data[idx]
        question = ex["question"]
        answer = ex["answer"]

        # The GSM8K answer field is: "step-by-step reasoning\n#### number"
        # We keep the full CoT reasoning but strip calculator annotations.
        clean_answer = _strip_calculator(answer)

        parts.append("Question: {}\nAnswer: {}".format(question, clean_answer))

    return "\n\n".join(parts) + "\n\n"


def load(num_shots: int = 8):
    """Load GSM8K test examples with optional few-shot CoT prompting.

    Args:
        num_shots: Number of Chain-of-Thought exemplars to prepend to each
                   test prompt.  Set to 0 for zero-shot (legacy behaviour).
                   Default is 8 to match the DeepSeek-MoE paper / OpenCompass.
    """
    dataset = None
    last_err = None
    for name, cfg in [("gsm8k", "main"), ("openai/gsm8k", "main")]:
        try:
            dataset = load_dataset(name, cfg)
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
    if dataset is None:
        raise RuntimeError("Failed to load GSM8K: {}".format(last_err))

    prefix = _build_fewshot_prefix(dataset, num_shots)

    split = "test" if "test" in dataset else next(iter(dataset.keys()))
    examples = []
    for ex in dataset[split]:
        question = ex["question"]
        gold_field = ex["answer"]
        gold = extract_final_number(gold_field.split("####")[-1])
        examples.append({
            "prompt": "{}Question: {}\nAnswer:".format(prefix, question),
            "gold": gold,
        })
    return examples
