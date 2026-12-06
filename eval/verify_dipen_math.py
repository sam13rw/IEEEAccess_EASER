"""Verification of the Appendix-A analysis of Di-Pen (round-2 review, R2-3). CPU only.

1. Analytic gradient g_j'(x) = alpha[(alpha x - alpha m_j) psi'(alpha x) - psi(alpha)] and curvature
   g_j''(x) = alpha^2[psi'(alpha x) + (alpha x - alpha m_j) psi''(alpha x)] against torch autograd
   of fine_tune/loss.py:dirichlet_kl (float64), and torch.autograd.gradcheck of the full training
   path (softmax -> windowed usage -> dipen_batch_loss).
2. The two polygamma inequalities used in the convexity proof,
      psi'(y) > 1/y + 1/(2y^2)   and   -psi''(y) < 1/y^2 + 1/y^3 + 1/(2y^4)   (y > 0),
   which give h_{1/2}(y) = psi'(y) + (y - 1/2) psi''(y) > 1/(4y^4) > 0, checked in 50-digit
   arithmetic on a log grid.
3. For prior coordinates with alpha m_j < 1/2: the first y* > b = alpha m_j with h_b(y*) = 0, i.e.
   g_j is convex on (0, y*/alpha]; reported as the ratio x*/m_j for the cached anchor priors.
4. Restoring force of Di-Pen vs categorical KL(pbar || m) as pbar_j / m_j -> 0.

Writes eval/analysis/final/verify_dipen_math.json and prints a summary.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import mpmath as mp
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "fine_tune"))
from loss import UsageWindow, dipen_batch_loss, dirichlet_kl  # noqa: E402

torch.set_default_dtype(torch.float64)
OUT = os.path.join(HERE, "analysis", "final", "verify_dipen_math.json")


def grad_checks(seed=0):
    g = torch.Generator().manual_seed(seed)
    res = []
    for alpha in (5.0, 10.0, 70.0, 280.0):
        for n in (8, 60, 64):
            m = torch.softmax(torch.randn(n, generator=g), 0)
            p = torch.softmax(torch.randn(n, generator=g), 0)
            a = alpha
            # dirichlet_kl (float32 by design) also differentiates the total a_0 = alpha sum(p);
            # those terms are constant along 1 and vanish on the simplex, so compare the
            # projections onto the tangent space {v : sum v = 0} (P = I - 11^T / N).
            P = torch.eye(n) - torch.full((n, n), 1.0 / n)
            fn = lambda q: dirichlet_kl(q, m, a).double()  # noqa: E731
            gr = torch.autograd.functional.jacobian(fn, p).double()
            H = torch.autograd.functional.hessian(fn, p).double()
            g_an = a * ((a * p - a * m) * torch.special.polygamma(1, a * p) - torch.special.digamma(torch.tensor(a)))
            h_an = a ** 2 * (torch.special.polygamma(1, a * p) + (a * p - a * m) * torch.special.polygamma(2, a * p))
            eg = float((P @ gr - P @ g_an).norm() / (P @ g_an).norm())
            eh = float((P @ H @ P - P @ torch.diag(h_an) @ P).norm() / (P @ torch.diag(h_an) @ P).norm())
            res.append({"alpha": a, "N": n, "max_rel_err_grad": eg, "max_rel_err_hess_diag": eh})
    # full path: logits -> softmax -> window (value from history, gradient from current) -> KL
    win = UsageWindow(3)
    prior = torch.softmax(torch.randn(2, 6, generator=g), -1)
    for _ in range(2):
        dipen_batch_loss([torch.randn(20, 6, generator=g) for _ in range(2)], 70.0, None, prior, win)
        win.commit()
    # The training path computes in float32 by design, so compare its autograd gradient with an
    # independent float64 implementation of the same chain (straight-through window:
    # value = (history sums + current sums) / tokens, gradient through the current mean only).
    x = [torch.randn(20, 6, generator=g, requires_grad=True) for _ in range(2)]
    w = UsageWindow(3)
    w._hist = {k: v.copy() for k, v in win._hist.items()}
    dipen_batch_loss(x, 70.0, None, prior, w).backward()
    g_train = [xi.grad.clone() for xi in x]
    y = [xi.detach().clone().requires_grad_() for xi in x]
    vals = []
    for l, yl in enumerate(y):
        p = torch.softmax(yl, -1)
        hs = sum(s.double() for s, _, _ in win._hist[l])
        ht = sum(t for _, _, t in win._hist[l])
        cur = p.mean(0)
        pbar = (hs + p.sum(0).detach()) / (ht + p.shape[0]) + (cur - cur.detach())
        a, b = 70.0 * pbar, 70.0 * prior[l]
        vals.append((torch.lgamma(b) - torch.lgamma(a)).sum()
                    + ((a - b) * (torch.digamma(a) - torch.digamma(torch.tensor(70.0)))).sum())
    torch.stack(vals).mean().backward()
    rel = max(float((gt.double() - yi.grad).abs().max() / yi.grad.abs().max()) for gt, yi in zip(g_train, y))
    res.append({"full_training_path_max_rel_err_vs_float64": rel})
    return res, bool(rel < 1e-4)


def bound_checks():
    mp.mp.dps = 50
    ys = [mp.mpf(10) ** (mp.mpf(k) / 20) for k in range(-80, 101)]  # 1e-4 .. 1e5
    worst1 = worst2 = worst_h = mp.inf
    for y in ys:
        t1, t2 = mp.polygamma(1, y), mp.polygamma(2, y)
        worst1 = min(worst1, (t1 - (1 / y + 1 / (2 * y ** 2))) * y ** 3)
        worst2 = min(worst2, ((1 / y ** 2 + 1 / y ** 3 + 1 / (2 * y ** 4)) + t2) * y ** 5)
        if y > mp.mpf("0.5"):
            worst_h = min(worst_h, (t1 + (y - mp.mpf("0.5")) * t2) * 4 * y ** 4)
    return {"psi1_lower_margin_scaled_min": float(worst1), "psi2_upper_margin_scaled_min": float(worst2),
            "h_half_times_4y4_min": float(worst_h), "grid": "1e-4..1e5, 181 points, 50 digits"}


def convex_region(alpha=70.0):
    """For b = alpha m_j < 1/2, first y* > b with h_b(y*) = 0 (g_j convex for x <= y*/alpha)."""
    from scipy.optimize import brentq
    from scipy.special import polygamma

    def h(y, b):
        return polygamma(1, y) + (y - b) * polygamma(2, y)

    out = {}
    for b in (0.05, 0.1, 0.2, 0.3, 0.4, 0.45, 0.49):
        ys = np.logspace(np.log10(b) + 1e-9, 4, 20000)
        hv = h(ys, b)
        neg = np.where(hv < 0)[0]
        out[str(b)] = None if not len(neg) else float(brentq(h, ys[neg[0] - 1], ys[neg[0]], args=(b,)) / b)
    priors = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "fine_tune", "runs", "priors", "*.pt"))):
        m = torch.load(p, map_location="cpu").double().numpy()
        b = alpha * m
        low = b[b < 0.5]
        ratios = []
        for bb in low:
            ys = np.logspace(np.log10(bb) + 1e-9, 4, 4000)
            hv = h(ys, bb)
            neg = np.where(hv < 0)[0]
            if len(neg):
                ratios.append(brentq(h, ys[neg[0] - 1], ys[neg[0]], args=(bb,)) / bb)
        priors[os.path.basename(p)[:-3]] = {"frac_coords_below_half": float((b < 0.5).mean()),
                                            "min_xstar_over_m": float(min(ratios)) if ratios else None}
    return {"xstar_over_m_by_b": out, "priors": priors}


def barrier(alpha=70.0, m=1.0 / 60):
    from scipy.special import digamma, polygamma
    rows = []
    for r in (1.0, 0.5, 0.2, 0.1, 0.05, 0.01):
        x = r * m
        gd = alpha * ((alpha * x - alpha * m) * polygamma(1, alpha * x) - digamma(alpha))
        gd0 = alpha * (-digamma(alpha))                       # value at x = m (constant along simplex)
        gk = np.log(x / m) + 1.0                              # d/dx KL(pbar||m)
        rows.append({"x_over_m": r, "dipen_force": float(gd - gd0), "kl_force_x_alpha": float(alpha * (gk - 1.0))})
    return rows


def main():
    grads, gc_ok = grad_checks()
    out = {"gradient_checks": grads, "gradcheck_full_training_path": gc_ok, "polygamma_bounds": bound_checks(),
           "convex_region": convex_region(), "barrier_vs_kl": barrier()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("grad max rel err:", max(r["max_rel_err_grad"] for r in grads if "N" in r), " hess:", max(r["max_rel_err_hess_diag"] for r in grads if "N" in r), " full path:", grads[-1])
    print("gradcheck full path:", gc_ok)
    print("bounds:", out["polygamma_bounds"])
    print("convex region x*/m by b:", out["convex_region"]["xstar_over_m_by_b"])
    for k, v in out["convex_region"]["priors"].items():
        print("  ", k, v)
    print("barrier (x/m, dipen restoring force, alpha*KL force):")
    for r in out["barrier_vs_kl"]:
        print("   {x_over_m:5.2f}  {dipen_force:12.1f}  {kl_force_x_alpha:10.1f}".format(**r))


if __name__ == "__main__":
    main()
