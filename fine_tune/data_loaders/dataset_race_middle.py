"""RACE-middle fine-tuning loader (reading-comprehension multiple choice).

Format:  Article: {article}\nQuestion: {q}\nA. ..\nB. ..\nC. ..\nD. ..\nAnswer: {letter}

NOTE: RACE passages are long; use max_seq_length=1024 (set via experiment_config.json
training.max_seq_length_overrides) to avoid truncating the article.
"""
from __future__ import annotations

from datasets import load_dataset

from .common import LETTERS, build_mcq_prompt, tokenize_causal

DATASET_KEY = "race_middle"
_CONFIG = "middle"


def load(tokenizer, max_seq_length: int):
    dataset = load_dataset("ehovy/race", _CONFIG)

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
            texts.append("{} {}".format(prompt, gold_letter))
            prompts.append(prompt)
        return tokenize_causal(tokenizer, texts, max_seq_length, prompts=prompts)

    split = "train" if "train" in dataset else next(iter(dataset.keys()))
    return dataset.map(
        preprocess, batched=True, remove_columns=dataset[split].column_names,
        desc="Tokenizing RACE-middle",
    )
