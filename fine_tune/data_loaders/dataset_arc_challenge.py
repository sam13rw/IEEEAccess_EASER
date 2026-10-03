"""ARC-Challenge fine-tuning loader (multiple choice).

Format:  Question: {q}\nA. ..\nB. ..\n...\nAnswer: {letter}
"""
from __future__ import annotations

from datasets import load_dataset

from .common import LETTERS, build_mcq_prompt, train_rows, normalize_choices, tokenize_causal

DATASET_KEY = "arc_challenge"


def load(tokenizer, max_seq_length: int, max_train_samples: int = None, seed: int = None):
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

    split = "train" if "train" in dataset else next(iter(dataset.keys()))
    train_split = train_rows(dataset, DATASET_KEY)

    def preprocess(examples):
        questions = examples.get("question", [])
        choices = examples.get("choices", [])
        answer_keys = examples.get("answerKey", [])
        texts = []
        prompts = []
        for q, ch, key in zip(questions, choices, answer_keys):
            options, gold_idx = normalize_choices(ch, key)
            prompt = build_mcq_prompt(q, options)
            # See dataset_arc_easy.py: supervise letter + option text, not just the
            # bare letter, to avoid collapsing to a content-independent constant answer.
            texts.append("{} {}. {}".format(prompt, LETTERS[gold_idx], options[gold_idx]))
            prompts.append(prompt)
        return tokenize_causal(tokenizer, texts, max_seq_length, prompts=prompts)

    return {"train": train_split.map(
        preprocess, batched=True, remove_columns=train_split.column_names,
        desc="Tokenizing ARC-Challenge",
    )}
