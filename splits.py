"""Fixed, seed-independent train / validation / test splits shared by fine_tune/ and eval/.

Every (dataset) gets ONE split definition, written once to ``splits/<dataset>.json``
and reused by every method, configuration, and training seed, so the only thing a
training seed changes is initialisation and data order, never the data itself.

Rules
-----
- test: the official test split. Only read by eval_cell.py with ``--split test``.
- val:  the official validation split when the dataset has one (ARC, RACE,
        OpenBookQA, BoolQ); otherwise a fixed slice carved out of the train split
        (MATH, GSM8K). Capped to ``val_max`` rows by a fixed-seed subsample.
- train: the train split minus any carved validation rows, capped to
        ``max_train_samples`` rows by a fixed-seed subsample (``split_seed``).

The subsample seed is ``split_seed`` from experiment_config.json, NOT the training
seed (the old pipeline drew a different RACE subset for every training seed).
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLIT_DIR = os.path.join(ROOT, "splits")
CONFIG_PATH = os.path.join(ROOT, "experiment_config.json")

# dataset key -> (hf name candidates, hf config, official validation split name or None)
HF_SOURCES: Dict[str, tuple] = {
    "arc_easy": ([("ai2_arc", "ARC-Easy"), ("allenai/ai2_arc", "ARC-Easy")], "validation"),
    "arc_challenge": ([("ai2_arc", "ARC-Challenge"), ("allenai/ai2_arc", "ARC-Challenge")], "validation"),
    "race_middle": ([("ehovy/race", "middle")], "validation"),
    "race_high": ([("ehovy/race", "high")], "validation"),
    "openbookqa": ([("openbookqa", "main"), ("allenai/openbookqa", "main")], "validation"),
    "boolq": ([("google/boolq", None)], "validation"),
    "math": ([("EleutherAI/hendrycks_math", "algebra")], None),
    "gsm8k": ([("gsm8k", "main"), ("openai/gsm8k", "main")], None),
}


def _cfg() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def load_hf(dataset_key: str):
    """Load the HF DatasetDict for a dataset key (first candidate that works)."""
    from datasets import load_dataset  # local import keeps this module light

    cands, _ = HF_SOURCES[dataset_key]
    last = None
    for name, conf in cands:
        try:
            return load_dataset(name, conf) if conf else load_dataset(name)
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError("Could not load {}: {}".format(dataset_key, last))


def _subsample(n: int, k: int, seed: int) -> List[int]:
    idx = np.arange(n)
    if k is not None and k < n:
        idx = np.sort(np.random.default_rng(seed).permutation(n)[:k])
    return [int(i) for i in idx]


def build_split(dataset_key: str, ds=None) -> dict:
    scfg = _cfg()["splits"]
    seed = int(scfg["split_seed"])
    val_max = int(scfg["val_max"])
    carve_frac = float(scfg["carve_val_frac"])
    max_train = int(_cfg()["training"]["max_train_samples"])
    ds = ds if ds is not None else load_hf(dataset_key)
    _, official_val = HF_SOURCES[dataset_key]
    n_train_raw = len(ds["train"])

    if official_val and official_val in ds:
        val_source = official_val
        val_idx = _subsample(len(ds[official_val]), val_max, seed)
        train_pool = list(range(n_train_raw))
    else:
        # carve a fixed validation slice out of the train split
        val_source = "train"
        perm = np.random.default_rng(seed).permutation(n_train_raw)
        n_val = min(val_max, max(1, int(round(carve_frac * n_train_raw))))
        val_idx = sorted(int(i) for i in perm[:n_val])
        train_pool = sorted(int(i) for i in perm[n_val:])

    if len(train_pool) > max_train:
        pick = _subsample(len(train_pool), max_train, seed + 1)
        train_idx = [train_pool[i] for i in pick]
    else:
        train_idx = train_pool

    return {
        "dataset": dataset_key,
        "split_seed": seed,
        "val_max": val_max,
        "carve_val_frac": carve_frac,
        "max_train_samples": max_train,
        "train_source": "train",
        "val_source": val_source,
        "n_train_raw": n_train_raw,
        "train_idx": train_idx,
        "val_idx": val_idx,
    }


def get_split(dataset_key: str, ds=None) -> dict:
    """Return the cached split definition, creating it once if missing.

    Refuses to silently change an existing split: if the config parameters differ from
    the cached file, raise (delete the file deliberately to regenerate).
    """
    os.makedirs(SPLIT_DIR, exist_ok=True)
    path = os.path.join(SPLIT_DIR, "{}.json".format(dataset_key))
    scfg = _cfg()["splits"]
    if os.path.exists(path):
        with open(path) as f:
            sp = json.load(f)
        want = (int(scfg["split_seed"]), int(scfg["val_max"]), float(scfg["carve_val_frac"]),
                int(_cfg()["training"]["max_train_samples"]))
        have = (sp["split_seed"], sp["val_max"], sp["carve_val_frac"], sp["max_train_samples"])
        if want != have:
            raise RuntimeError(
                "splits/{}.json was built with {} but config says {}; delete it deliberately "
                "to regenerate".format(dataset_key, have, want)
            )
        return sp
    sp = build_split(dataset_key, ds)
    tmp = path + ".tmp{}".format(os.getpid())
    with open(tmp, "w") as f:
        json.dump(sp, f)
    os.replace(tmp, path)
    return sp


def select_rows(ds, dataset_key: str, split: str):
    """Return the HF Dataset rows for split in {'train','val','test'}."""
    if split == "test":
        name = "test" if "test" in ds else next(iter(ds.keys()))
        return ds[name]
    sp = get_split(dataset_key, ds)
    if split == "train":
        return ds[sp["train_source"]].select(sp["train_idx"])
    if split == "val":
        return ds[sp["val_source"]].select(sp["val_idx"])
    raise ValueError("split must be train/val/test, got {}".format(split))
