"""General-ability benchmarks used to measure forgetting after fine-tuning.

None of these datasets is used for fine-tuning or for selection. Each item is scored with
the same multiple-choice harness as the main evaluation (letter options, log-probability
of the option letter), so the base model and every fine-tuned model see identical prompts.

  mmlu        MMLU test, fixed random subset of 1000 questions (57 subjects, 4 options)
  hellaswag   HellaSwag validation, fixed random subset of 1000 contexts (4 endings)
  winogrande  WinoGrande (xl) validation, all 1267 sentences (2 options)

Subset indices are drawn once with split_seed and frozen in splits/retention_<name>.json.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from eval_datasets.common import build_mcq_prompt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SPLIT_DIR = os.path.join(ROOT, "splits")

SOURCES = {
    "mmlu": ("cais/mmlu", "all", "test", 1000),
    "hellaswag": ("Rowan/hellaswag", None, "validation", 1000),
    "winogrande": ("allenai/winogrande", "winogrande_xl", "validation", None),
}
BENCHMARKS = tuple(SOURCES)


def _indices(name: str, n_total: int, k) -> list:
    path = os.path.join(SPLIT_DIR, "retention_{}.json".format(name))
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        if d["n_total"] != n_total:
            raise RuntimeError("{} changed size: {} vs {}".format(path, n_total, d["n_total"]))
        return d["idx"]
    with open(os.path.join(ROOT, "experiment_config.json")) as f:
        seed = int(json.load(f)["splits"]["split_seed"])
    idx = list(range(n_total)) if k is None or k >= n_total else \
        sorted(int(i) for i in np.random.default_rng(seed).permutation(n_total)[:k])
    tmp = path + ".tmp{}".format(os.getpid())
    with open(tmp, "w") as f:
        json.dump({"name": name, "split_seed": seed, "n_total": n_total, "idx": idx}, f)
    os.replace(tmp, path)
    return idx


def _hellaswag_clean(text: str) -> str:
    # standard HellaSwag preprocessing (WikiHow artifacts)
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def load(name: str):
    from datasets import load_dataset  # noqa: PLC0415

    repo, conf, split, k = SOURCES[name]
    ds = load_dataset(repo, conf, split=split) if conf else load_dataset(repo, split=split)
    rows = ds.select(_indices(name, len(ds), k))
    out = []
    for r in rows:
        if name == "mmlu":
            q, opts, gold = r["question"], list(r["choices"]), int(r["answer"])
        elif name == "hellaswag":
            q = "Choose the most plausible continuation. " + _hellaswag_clean(
                r["activity_label"] + ": " + r["ctx"])
            opts, gold = [_hellaswag_clean(e) for e in r["endings"]], int(r["label"])
        else:
            q = "Which option correctly fills the blank? " + r["sentence"]
            opts, gold = [r["option1"], r["option2"]], int(r["answer"]) - 1
        out.append({"prompt": build_mcq_prompt(q, opts), "num_options": len(opts), "gold_index": gold})
    return out
