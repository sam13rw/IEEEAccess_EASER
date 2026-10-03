"""BoolQ fine-tuning loader.

Format:  Passage: {p}\nQuestion: {q}\nAnswer: yes|no
"""
from __future__ import annotations

from datasets import load_dataset

from .common import train_rows, tokenize_causal

DATASET_KEY = "boolq"


def load(tokenizer, max_seq_length: int, max_train_samples: int = None, seed: int = None):
    dataset = load_dataset("google/boolq")
    train_split = train_rows(dataset, DATASET_KEY)

    def preprocess(examples):
        passages = examples.get("passage", [])
        questions = examples.get("question", [])
        answers = examples.get("answer", [])
        texts = []
        prompts = []
        for p, q, a in zip(passages, questions, answers):
            ans = "yes" if bool(a) else "no"
            prompt = "Passage: {}\nQuestion: {}\nAnswer:".format(p or "", q or "")
            texts.append("{} {}".format(prompt, ans))
            prompts.append(prompt)
        return tokenize_causal(tokenizer, texts, max_seq_length, prompts=prompts)

    return {"train": train_split.map(
        preprocess, batched=True, remove_columns=train_split.column_names,
        desc="Tokenizing BoolQ",
    )}
