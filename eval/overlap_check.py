"""Train/evaluation overlap check (CPU only).

For every fine-tune -> eval pairing, compares the rows the model was actually fine-tuned
on (the fixed train split) against the validation and test rows it is scored on, and
compares validation against test inside each eval dataset (selection vs reporting).

Two measures, both on normalized text (NFKC, lowercase, punctuation removed,
whitespace collapsed):
  exact     the normalized item occurs verbatim in the reference set;
  8-gram    containment = fraction of the item's word 8-grams that occur anywhere in the
            reference set; an item is flagged when containment >= FLAG (0.5). Items shorter
            than 8 words use their full length as n.

Items are the question with its answer options (ARC, OpenBookQA, RACE), the question
(BoolQ, GSM8K) or the problem (MATH). RACE and BoolQ passages are also checked on their
own, since a shared article with different questions is the likeliest leak there.
Pretraining corpora of the backbones are unknown, so pretraining contamination is not
covered by this check.

Usage:
    python overlap_check.py
Writes eval/analysis/overlap/{overlap_summary.csv, overlap_summary.md, flagged.json}.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import splits  # noqa: E402

N = 8
FLAG = 0.5
OUT = os.path.join(HERE, "analysis", "overlap")

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


def norm_tokens(text: str):
    t = unicodedata.normalize("NFKC", text).lower()
    t = _PUNCT.sub(" ", t)
    return _WS.sub(" ", t).strip().split()


def _choices(field):
    return list(field["text"]) if isinstance(field, dict) else list(field)


def item_text(key: str, row) -> str:
    if key in ("arc_easy", "arc_challenge"):
        return row["question"] + " " + " ".join(_choices(row["choices"]))
    if key == "openbookqa":
        return row["question_stem"] + " " + " ".join(_choices(row["choices"]))
    if key in ("race_middle", "race_high"):
        return row["question"] + " " + " ".join(row["options"])
    if key == "boolq":
        return row["question"]
    if key == "math":
        return row["problem"]
    if key == "gsm8k":
        return row["question"]
    raise KeyError(key)


def passage_text(key: str, row):
    if key in ("race_middle", "race_high"):
        return row["article"]
    if key == "boolq":
        return row["passage"]
    return None


class Reference:
    """n-gram sets of a reference collection; n-gram sets for n < N are built lazily."""

    def __init__(self, token_lists):
        self.token_lists = [t for t in token_lists if t]
        self.exact = set(" ".join(t) for t in self.token_lists)
        self.grams = {}

    def gram_set(self, n):
        if n not in self.grams:
            s = set()
            for t in self.token_lists:
                for i in range(len(t) - n + 1):
                    s.add(" ".join(t[i:i + n]))
            self.grams[n] = s
        return self.grams[n]

    def score(self, toks):
        if not toks:
            return False, 0.0
        n = min(N, len(toks))
        grams = [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        ref = self.gram_set(n)
        hit = sum(1 for g in grams if g in ref)
        return " ".join(toks) in self.exact, hit / len(grams)


def rows(key, split, cache={}):
    if key not in cache:
        cache[key] = splits.load_hf(key)
    return splits.select_rows(cache[key], key, split)


def compare(ref_key, ref_split, ev_key, ev_split, level):
    extract = item_text if level == "item" else passage_text
    ref_rows = rows(ref_key, ref_split)
    ref_texts = [extract(ref_key, r) for r in ref_rows]
    if any(t is None for t in ref_texts):
        return None
    ev_all = [extract(ev_key, r) for r in rows(ev_key, ev_split)]
    if any(t is None for t in ev_all):
        return None
    # passages repeat across questions (RACE): deduplicate both sides
    ev_texts = ev_all
    if level == "passage":
        ref_texts = list(dict.fromkeys(ref_texts))
        ev_texts = list(dict.fromkeys(ev_all))
    ref = Reference([norm_tokens(t) for t in ref_texts])
    n_exact = n_flag = 0
    conts = []
    flagged = []
    flagged_texts = set()
    for t in ev_texts:
        toks = norm_tokens(t)
        exact, c = ref.score(toks)
        conts.append(c)
        n_exact += exact
        if exact or c >= FLAG:
            n_flag += 1
            flagged_texts.add(t)
            if len(flagged) < 25:
                flagged.append({"containment": round(c, 3), "exact": exact, "text": t[:400]})
    n = len(ev_texts)
    # row indices (in eval split order) of every flagged item, or of every question on a
    # flagged passage, for the sensitivity analysis that drops them
    flagged_rows = [i for i, t in enumerate(ev_all) if t in flagged_texts]
    return {
        "reference": "{}:{}".format(ref_key, ref_split), "evaluated": "{}:{}".format(ev_key, ev_split),
        "level": level, "n_reference": len(ref_texts), "n_evaluated": n,
        "exact": n_exact, "flagged": n_flag, "flagged_pct": 100.0 * n_flag / max(n, 1),
        "mean_containment": sum(conts) / max(n, 1), "max_containment": max(conts) if conts else 0.0,
        "examples": flagged, "flagged_rows": flagged_rows,
    }


def main():
    with open(os.path.join(ROOT, "experiment_config.json")) as f:
        cfg = json.load(f)
    jobs = []
    for ft, evs in cfg["pairing"].items():
        # in-domain validation (reported for datasets that are also eval datasets)
        if ft in cfg["eval_datasets"]:
            jobs.append((ft, "train", ft, "val"))
        for ev in evs:
            jobs.append((ft, "train", ev, "val"))
            jobs.append((ft, "train", ev, "test"))
    for ev in cfg["eval_datasets"]:
        jobs.append((ev, "val", ev, "test"))
    jobs = list(dict.fromkeys(jobs))

    results = []
    for ref_key, ref_split, ev_key, ev_split in jobs:
        for level in ("item", "passage"):
            r = compare(ref_key, ref_split, ev_key, ev_split, level)
            if r is None:
                continue
            results.append(r)
            print("{:>24} vs {:<22} {:7} n={:5d} exact={:4d} flagged={:4d} ({:5.2f}%) mean8g={:.3f}".format(
                r["reference"], r["evaluated"], level, r["n_evaluated"], r["exact"], r["flagged"],
                r["flagged_pct"], r["mean_containment"]), flush=True)

    os.makedirs(OUT, exist_ok=True)
    cols = ["reference", "evaluated", "level", "n_reference", "n_evaluated", "exact", "flagged",
            "flagged_pct", "mean_containment", "max_containment"]
    with open(os.path.join(OUT, "overlap_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    ids = defaultdict(set)  # "ref|evaluated" -> union of item- and passage-level rows
    for r in results:
        ids["{}|{}".format(r["reference"], r["evaluated"])].update(r["flagged_rows"])
    with open(os.path.join(OUT, "flagged_rows.json"), "w") as f:
        json.dump({k: sorted(v) for k, v in sorted(ids.items())}, f, indent=1)
    with open(os.path.join(OUT, "flagged.json"), "w") as f:
        json.dump([{k: r[k] for k in ("reference", "evaluated", "level", "examples")} for r in results
                   if r["examples"]], f, indent=2)
    lines = ["# Train / evaluation overlap ({}-gram containment, flag >= {})".format(N, FLAG), "",
             "| reference | evaluated | level | n | exact | flagged | flagged % | mean containment |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append("| {} | {} | {} | {} | {} | {} | {:.2f} | {:.3f} |".format(
            r["reference"], r["evaluated"], r["level"], r["n_evaluated"], r["exact"], r["flagged"],
            r["flagged_pct"], r["mean_containment"]))
    with open(os.path.join(OUT, "overlap_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
