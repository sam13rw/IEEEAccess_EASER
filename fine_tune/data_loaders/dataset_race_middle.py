"""RACE-middle fine-tuning loader (reading-comprehension multiple choice).

Format:  Article: {article}\nQuestion: {q}\nA. ..\nB. ..\nC. ..\nD. ..\nAnswer: {letter}

NOTE: RACE passages are long; use max_seq_length=1024 (set via experiment_config.json
training.max_seq_length_overrides) to avoid truncating the article.
"""
from __future__ import annotations

from datasets import load_dataset

from .common import LETTERS, build_mcq_prompt, train_rows, tokenize_causal

DATASET_KEY = "race_middle"
_CONFIG = "middle"


def load(tokenizer, max_seq_length: int, max_train_samples: int = None, seed: int = None):
    dataset = load_dataset("ehovy/race", _CONFIG)

    split = "train" if "train" in dataset else next(iter(dataset.keys()))
    train_split = train_rows(dataset, DATASET_KEY)

    def preprocess(examples):
        articles = examples.get("article", [])
        questions = examples.get("question", [])
        options_list = examples.get("options", [])
        answers = examples.get("answer", [])
        texts = []
        prompts = []
        for article, q, options, ans in zip(articles, questions, options_list, answers):
            prompt = build_mcq_prompt(q, list(options), article=article)
            gold_letter = str(ans).strip()
            if gold_letter not in LETTERS:
                gold_letter = LETTERS[0]
            gold_idx = LETTERS.index(gold_letter)
            option_text = options[gold_idx] if gold_idx < len(options) else ""
            # See dataset_arc_easy.py: supervise letter + option text, not just the
            # bare letter, to avoid collapsing to a content-independent constant answer.
            texts.append("{} {}. {}".format(prompt, gold_letter, option_text))
            prompts.append(prompt)
        return tokenize_causal(tokenizer, texts, max_seq_length, prompts=prompts)

    return {"train": train_split.map(
        preprocess, batched=True, remove_columns=train_split.column_names,
        desc="Tokenizing RACE-middle",
    )}
