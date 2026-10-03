"""Calibration and accuracy metrics with bootstrap CIs over eval examples.

All metrics operate on per-example arrays:
  - conf[i]   : model confidence in its prediction for example i (in [0, 1])
  - correct[i]: 1.0 if prediction is correct else 0.0
  - brier[i]  : per-example Brier contribution
                (MCQ: sum_k (p_k - onehot_k)^2 ; binary: (conf - correct)^2)
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np


def accuracy(correct) -> float:
    correct = np.asarray(correct, dtype=float)
    return float(correct.mean()) if correct.size else float("nan")


def expected_calibration_error(conf, correct, n_bins: int = 15) -> float:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = conf.size
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        m = int(mask.sum())
        if m == 0:
            continue
        ece += (m / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def brier(brier_contrib) -> float:
    brier_contrib = np.asarray(brier_contrib, dtype=float)
    return float(brier_contrib.mean()) if brier_contrib.size else float("nan")


def bootstrap_cis(
    conf, correct, brier_contrib,
    n_boot: int = 2000, ci: float = 0.95, n_bins: int = 15, seed: int = 1234,
) -> Dict[str, List[float]]:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    brier_contrib = np.asarray(brier_contrib, dtype=float)
    n = correct.size
    rng = np.random.default_rng(seed)
    accs, eces, briers = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        accs.append(correct[idx].mean())
        eces.append(expected_calibration_error(conf[idx], correct[idx], n_bins))
        briers.append(brier_contrib[idx].mean())
    lo_p = (1.0 - ci) / 2.0 * 100.0
    hi_p = (1.0 + ci) / 2.0 * 100.0

    def _ci(x):
        return [float(np.percentile(x, lo_p)), float(np.percentile(x, hi_p))]

    return {"accuracy_ci": _ci(accs), "ece_ci": _ci(eces), "brier_ci": _ci(briers)}
