"""OpenBookQA fine-tuning loader (multiple choice).

Format:  Question: {stem}\nA. ..\nB. ..\nC. ..\nD. ..\nAnswer: {letter}
"""
from __future__ import annotations

from datasets import load_dataset

from .common import LETTERS, build_mcq_prompt, train_rows, normalize_choices, tokenize_causal

DATASET_KEY = "openbookqa"


def load(tokenizer, max_seq_length: int, max_train_samples: int = None, seed: int = None):
    dataset = None
    last_err = None
    for name, cfg in [("openbookqa", "main"), ("openbookqa", None), ("allenai/openbookqa", "main")]:
        try:
            dataset = load_dataset(name, cfg) if cfg else load_dataset(name)
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
    if dataset is None:
        raise RuntimeError("Failed to load OpenBookQA: {}".format(last_err))

    split = "train" if "train" in dataset else next(iter(dataset.keys()))
    train_split = train_rows(dataset, DATASET_KEY)

    def preprocess(examples):
        stems = examples.get("question_stem", [])
        choices = examples.get("choices", [])
        answer_keys = examples.get("answerKey", [])
        texts = []
        prompts = []
        for stem, ch, key in zip(stems, choices, answer_keys):
            options, gold_idx = normalize_choices(ch, key)
            prompt = build_mcq_prompt(stem, options)
            # See dataset_arc_easy.py: supervise letter + option text, not just the
            # bare letter, to avoid collapsing to a content-independent constant answer.
            texts.append("{} {}. {}".format(prompt, LETTERS[gold_idx], options[gold_idx]))
            prompts.append(prompt)
        return tokenize_causal(tokenizer, texts, max_seq_length, prompts=prompts)

    return {"train": train_split.map(
        preprocess, batched=True, remove_columns=train_split.column_names,
        desc="Tokenizing OpenBookQA",
    )}
