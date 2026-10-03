"""Audit of the items flagged by overlap_check.py (CPU only).

For every flagged evaluation item, finds the fine-tuning (or validation) item it shares the
most word 8-grams with, compares the question stem and the answer options separately, and
assigns one category:

  duplicate        stem containment >= 0.5 and at least half of the options shared
                   (the same question);
  shared template  stem containment >= 0.5 but fewer than half of the options shared
                   (a stock stem such as "Which of the following is TRUE according to the
                   passage?" with different answers: a false positive of the n-gram flag);
  partial          anything else (e.g. a shared preamble followed by a different question).

Flagged passages (RACE, BoolQ) are paired with their best-matching reference passage and
marked 'shared article' when containment >= 0.5, together with the number of questions on
that article that are duplicates.

Writes eval/analysis/overlap/{audit.json, audit_items.tex, audit_passages.tex}.
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

from overlap_check import FLAG, N, OUT, item_text, norm_tokens, passage_text, rows

STEM_T = 0.5

# Verdicts after reading every flagged item next to its best match. Only disagreements with
# the rule are listed: a one-word change in a short stem ("writer"/"author") removes every
# 8-gram of the stem, so the rule under-calls these duplicates.
REVIEWED = {
    ("arc_easy:train", "arc_easy:val", 36): ("duplicate", "paraphrased stem, identical options"),
    ("race_high:train", "race_middle:test", 803): ("duplicate", "same question, 'writer' for 'author'"),
    ("race_high:val", "race_high:test", 891): ("duplicate", "same question, 'labour' for 'work'"),
}


def stem_options(key, row):
    if key in ("arc_easy", "arc_challenge"):
        c = row["choices"]
        return row["question"], list(c["text"]) if isinstance(c, dict) else list(c)
    if key == "openbookqa":
        c = row["choices"]
        return row["question_stem"], list(c["text"]) if isinstance(c, dict) else list(c)
    if key in ("race_middle", "race_high"):
        return row["question"], list(row["options"])
    if key == "boolq":
        return row["question"], []
    if key == "math":
        return row["problem"], []
    return row["question"], []


def grams(toks, n):
    return [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]


class Index:
    def __init__(self, token_lists):
        self.toks = token_lists
        self.by_n = {}

    def lookup(self, n):
        if n not in self.by_n:
            d = defaultdict(set)
            for j, t in enumerate(self.toks):
                for g in grams(t, n):
                    d[g].add(j)
            self.by_n[n] = d
        return self.by_n[n]

    def best(self, toks):
        n = min(N, len(toks))
        g = grams(toks, n)
        idx = self.lookup(n)
        cnt = Counter()
        for x in g:
            for j in idx.get(x, ()):
                cnt[j] += 1
        if not cnt:
            return None, 0.0
        j, c = cnt.most_common(1)[0]
        return j, c / len(g)


def containment(a_toks, b_toks):
    if not a_toks:
        return 0.0
    n = min(N, len(a_toks))
    bg = set(grams(b_toks, n))
    ag = grams(a_toks, n)
    return sum(1 for x in ag if x in bg) / max(len(ag), 1)


def audit_pair(ref_key, ref_split, ev_key, ev_split):
    ref_rows = list(rows(ref_key, ref_split))
    ev_rows = list(rows(ev_key, ev_split))
    out = {"reference": "{}:{}".format(ref_key, ref_split), "evaluated": "{}:{}".format(ev_key, ev_split),
           "items": [], "passages": []}
    # items
    ref_tok = [norm_tokens(item_text(ref_key, r)) for r in ref_rows]
    ix = Index(ref_tok)
    ref_exact = set(" ".join(t) for t in ref_tok)
    for i, r in enumerate(ev_rows):
        toks = norm_tokens(item_text(ev_key, r))
        exact = " ".join(toks) in ref_exact
        j, c = ix.best(toks)
        if j is None or not (exact or c >= FLAG):
            continue
        es, eo = stem_options(ev_key, r)
        rs, ro = stem_options(ref_key, ref_rows[j])
        sc = containment(norm_tokens(es), norm_tokens(rs))
        eo_n = set(" ".join(norm_tokens(o)) for o in eo)
        ro_n = set(" ".join(norm_tokens(o)) for o in ro)
        shared = len(eo_n & ro_n)
        opt_frac = shared / max(len(eo_n), 1) if eo_n else (1.0 if sc >= STEM_T else 0.0)
        if exact or (sc >= STEM_T and opt_frac >= 0.5):
            cat = "duplicate"
        elif sc >= STEM_T:
            cat = "shared template"
        else:
            cat = "partial"
        reviewed, note = REVIEWED.get((out["reference"], out["evaluated"], i), (cat, ""))
        out["items"].append({
            "row": i, "ref_row": j, "containment": round(c, 3), "stem_containment": round(sc, 3),
            "options_shared": shared, "n_options": len(eo_n), "category": cat,
            "reviewed": reviewed, "review_note": note,
            "eval_stem": es, "eval_options": eo, "ref_stem": rs, "ref_options": ro,
        })
    # passages
    if passage_text(ev_key, ev_rows[0]) is not None and passage_text(ref_key, ref_rows[0]) is not None:
        ref_p = list(dict.fromkeys(passage_text(ref_key, r) for r in ref_rows))
        pix = Index([norm_tokens(p) for p in ref_p])
        ev_p = defaultdict(list)
        for i, r in enumerate(ev_rows):
            ev_p[passage_text(ev_key, r)].append(i)
        dup_rows = set(x["row"] for x in out["items"] if x["reviewed"] == "duplicate")
        for p, qrows in ev_p.items():
            j, c = pix.best(norm_tokens(p))
            if j is None or c < FLAG:
                continue
            out["passages"].append({
                "containment": round(c, 3), "n_questions": len(qrows),
                "duplicate_questions": len(dup_rows & set(qrows)),
                "eval_passage": p, "ref_passage": ref_p[j],
            })
    return out


_ESC = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_",
        "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\^{}", "|": "\\textbar{}", "\u00b0": "\\textdegree{}"}


def _tex(s, n=None):
    s = " ".join(str(s).split())
    cut = bool(n and len(s) > n)
    if cut:
        s = s[:n].rsplit(" ", 1)[0]
    s = "".join(_ESC.get(ch, ch) for ch in s)
    return s + (" \\ldots" if cut else "")


_SHORT = {"arc_easy": "ARC-E", "arc_challenge": "ARC-C", "race_middle": "RACE-M", "race_high": "RACE-H",
          "openbookqa": "OBQA", "boolq": "BoolQ", "math": "MATH", "gsm8k": "GSM8K"}


def _pair(a):
    (rk, rs), (ek, es) = a["reference"].split(":"), a["evaluated"].split(":")
    return "{} {} $\\to$ {} {}".format(_SHORT[rk], rs, _SHORT[ek], es)


def main():
    with open(os.path.join(OUT, "flagged_rows.json")) as f:
        flagged = json.load(f)
    pairs = [k.split("|") for k, v in flagged.items() if v]
    audits = []
    for ref, ev in pairs:
        rk, rs = ref.split(":")
        ek, es = ev.split(":")
        a = audit_pair(rk, rs, ek, es)
        cats = Counter(x["reviewed"] for x in a["items"])
        print("{:>22} vs {:<20} items {:3d} {}  passages {:3d} (dup questions on them: {})".format(
            ref, ev, len(a["items"]), dict(cats), len(a["passages"]),
            sum(p["duplicate_questions"] for p in a["passages"])), flush=True)
        audits.append(a)
    with open(os.path.join(OUT, "audit.json"), "w") as f:
        json.dump(audits, f, indent=1)

    # LaTeX: every flagged item, with its best match
    L = ["% generated by eval/overlap_audit.py",
         "\\begin{longtable}{>{\\raggedright\\arraybackslash}p{0.12\\linewidth}p{0.34\\linewidth}p{0.34\\linewidth}p{0.08\\linewidth}}",
         "\\caption{Every evaluation item flagged by the 8-gram check, with the training (or validation) item it overlaps most and the 8-gram containment. Options are separated by a vertical bar. Category from the stem and option rule, followed by the verdict after reading both items when it differs: D duplicate, T shared template (false positive), P partial overlap.}\\label{tab:overlap_items}\\\\",
         "\\hline Pair & Evaluation item & Best-matching item & Cat. \\\\ \\hline \\endfirsthead",
         "\\hline Pair & Evaluation item & Best-matching item & Cat. \\\\ \\hline \\endhead"]
    code = {"duplicate": "D", "shared template": "T", "partial": "P"}
    for a in audits:
        for x in a["items"]:
            pair = _pair(a)
            ev = _tex(x["eval_stem"], 160) + (" \\textbar{} " + _tex(" | ".join(x["eval_options"]), 120) if x["eval_options"] else "")
            rf = _tex(x["ref_stem"], 160) + (" \\textbar{} " + _tex(" | ".join(x["ref_options"]), 120) if x["ref_options"] else "")
            cat = code[x["category"]]
            if x["reviewed"] != x["category"]:
                cat += "$\\to${}".format(code[x["reviewed"]])
            L.append("{} & {} & {} & {} ({:.2f}) \\\\".format(pair, ev, rf, cat, x["containment"]))
    L += ["\\hline", "\\end{longtable}"]
    with open(os.path.join(OUT, "audit_items.tex"), "w") as f:
        f.write("\n".join(L) + "\n")

    P = ["% generated by eval/overlap_audit.py",
         "\\begin{longtable}{>{\\raggedright\\arraybackslash}p{0.14\\linewidth}p{0.32\\linewidth}p{0.32\\linewidth}p{0.09\\linewidth}}",
         "\\caption{Every flagged passage (first 30 words) with its best-matching reference passage, the 8-gram containment, and the number of questions on the passage (duplicated questions in parentheses).}\\label{tab:overlap_passages}\\\\",
         "\\hline Pair & Evaluation passage & Best-matching passage & Cont. / Q \\\\ \\hline \\endfirsthead",
         "\\hline Pair & Evaluation passage & Best-matching passage & Cont. / Q \\\\ \\hline \\endhead"]
    for a in audits:
        for p in a["passages"]:
            pair = _pair(a)
            e = _tex(" ".join(p["eval_passage"].split()[:30])) + " \\ldots"
            r = _tex(" ".join(p["ref_passage"].split()[:30])) + " \\ldots"
            P.append("{} & {} & {} & {:.2f} / {} ({}) \\\\".format(pair, e, r, p["containment"], p["n_questions"], p["duplicate_questions"]))
    P += ["\\hline", "\\end{longtable}"]
    with open(os.path.join(OUT, "audit_passages.tex"), "w") as f:
        f.write("\n".join(P) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
