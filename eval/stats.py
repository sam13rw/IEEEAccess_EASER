"""Statistical aggregation and tests across seeds and across pairs.

- aggregate_seeds: mean / sd (sample) / n across seeds.
- paired_test: per (backbone, eval, fine_tune) comparison of proposed vs CE across the
  7 seeds. Primary: Wilcoxon signed-rank (paired). Fallback: Mann-Whitney U (rank-sum,
  allows unequal n) when pairing is impossible or all differences are zero.
- sign_test: across the 9 (fine-tune, eval) pairs, is proposed > CE more often than chance.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import stats


def aggregate_seeds(values: List[float]) -> Dict[str, float]:
    a = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if a.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "n": int(a.size),
    }


def cohens_d_paired(proposed, ce) -> float:
    diff = np.asarray(proposed, float) - np.asarray(ce, float)
    sd = diff.std(ddof=1) if diff.size > 1 else 0.0
    return float(diff.mean() / sd) if sd > 0 else 0.0


def paired_test(proposed_vals: List[float], ce_vals: List[float], higher_is_better: bool = True) -> Dict:
    proposed = np.asarray(proposed_vals, float)
    ce = np.asarray(ce_vals, float)
    result = {
        "n_proposed": int(proposed.size),
        "n_ce": int(ce.size),
        "mean_proposed": float(proposed.mean()) if proposed.size else float("nan"),
        "mean_ce": float(ce.mean()) if ce.size else float("nan"),
        "higher_is_better": higher_is_better,
    }

    paired = proposed.size == ce.size and proposed.size >= 1
    diffs = proposed - ce if paired else None

    if paired and np.any(diffs != 0):
        try:
            stat, p = stats.wilcoxon(proposed, ce)
            test = "wilcoxon_signed_rank"
        except Exception:  # noqa: BLE001
            stat, p = stats.mannwhitneyu(proposed, ce, alternative="two-sided")
            test = "mannwhitney_u"
        effect = cohens_d_paired(proposed, ce)
    elif proposed.size >= 1 and ce.size >= 1:
        stat, p = stats.mannwhitneyu(proposed, ce, alternative="two-sided")
        test = "mannwhitney_u"
        pooled = np.sqrt(((proposed.var(ddof=1) if proposed.size > 1 else 0.0)
                          + (ce.var(ddof=1) if ce.size > 1 else 0.0)) / 2.0)
        effect = float((proposed.mean() - ce.mean()) / pooled) if pooled > 0 else 0.0
    else:
        return {**result, "test": "none", "statistic": float("nan"),
                "p_value": float("nan"), "effect_size": float("nan")}

    return {
        **result,
        "test": test,
        "statistic": float(stat),
        "p_value": float(p),
        "effect_size": float(effect),
    }


def sign_test(paired_diffs: List[float]) -> Dict:
    """paired_diffs: one mean (proposed - ce) per (fine-tune, eval) pair."""
    diffs = [d for d in paired_diffs if d is not None and not np.isnan(d) and d != 0.0]
    n = len(diffs)
    pos = sum(1 for d in diffs if d > 0)
    if n == 0:
        return {"n": 0, "positive": 0, "p_value": float("nan")}
    p = stats.binomtest(pos, n, 0.5, alternative="two-sided").pvalue
    return {"n": n, "positive": pos, "p_value": float(p)}
