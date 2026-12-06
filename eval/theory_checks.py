"""Verification of the analytical results of Appendix A (round-2 review, R2-3). CPU only.

1. Gradient of the training-time penalty (fine_tune/loss.py: dirichlet_kl, as used by
   dipen_batch_loss) against the closed-form derivative g_j'(x) of the appendix, and of the
   full chain logits -> softmax -> usage -> KL against central finite differences in float64.
2. Second derivative g_j''(x) against autograd.
3. The two polygamma bounds used in the proof of the convexity statement, checked in
   50-digit arithmetic, and the resulting margin h_{1/2}(y) * 4 y^4 > 1.
4. For the empirical-Bayes priors actually used (fine_tune/runs/priors), the share of
   coordinates with alpha * m_j < 1/2 (outside the global-convexity condition) and, for those,
   the usage x*_j above which g_j'' < 0, compared with the largest usage observed in any run.

Writes eval/analysis/final/theory_checks.{json,md}.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import mpmath as mp
import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import polygamma

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "fine_tune"))
from loss import dipen_batch_loss, dirichlet_kl  # noqa: E402

OUT = os.path.join(HERE, "analysis", "final")
ALPHA = 70.0


def g1(x, m, a):
    """g_j'(x) of the appendix: alpha [ (alpha x - alpha m) psi'(alpha x) - psi(alpha) ]."""
    return a * ((a * x - a * m) * polygamma(1, a * x) - polygamma(0, a))


def g2(x, m, a):
    return a ** 2 * (polygamma(1, a * x) + (a * x - a * m) * polygamma(2, a * x))


def kl64(p, q, a):
    """float64 copy of loss.dirichlet_kl for finite differences."""
    A, B = a * p, a * q
    return (torch.lgamma(A.sum(-1)) - torch.lgamma(B.sum(-1)) + (torch.lgamma(B) - torch.lgamma(A)).sum(-1)
            + ((A - B) * (torch.digamma(A) - torch.digamma(A.sum(-1)).unsqueeze(-1))).sum(-1))


def check_gradients(n_trials=200, seed=0):
    rng = np.random.default_rng(seed)
    rel1, rel2, fd = [], [], []
    for t in range(n_trials):
        n = int(rng.choice([8, 60, 64]))
        m = rng.dirichlet(np.full(n, 5.0))
        p = rng.dirichlet(np.full(n, 5.0))
        # (1) training-time function (float32) vs closed form, projected on the tangent space
        pt = torch.tensor(p, dtype=torch.float32, requires_grad=True)
        dirichlet_kl(pt, torch.tensor(m, dtype=torch.float32), ALPHA).backward()
        ga = pt.grad.double().numpy()
        gc = g1(p, m, ALPHA)
        ga, gc = ga - ga.mean(), gc - gc.mean()
        rel1.append(float(np.abs(ga - gc).max() / (np.abs(gc).max() + 1e-12)))
        # (2) second derivative: autograd Hessian diagonal vs closed form (float64)
        x = torch.tensor(p, dtype=torch.float64, requires_grad=True)
        H = torch.autograd.functional.hessian(lambda z: kl64(z, torch.tensor(m), ALPHA), x)
        # On the simplex only the tangent space {v: sum v = 0} matters; the psi(a_0) and
        # lnGamma(a_0) terms add 1 w^T + w 1^T and 1 1^T in R^N, which vanish there.
        P = torch.eye(n, dtype=torch.float64) - 1.0 / n
        Hc = torch.diag(torch.tensor(g2(p, m, ALPHA)))
        rel2.append(float((P @ (H - Hc) @ P).abs().max() / (P @ Hc @ P).abs().max()))
        # (3) full chain through softmax and the batch usage: central differences in float64
        if t < 40:
            T = 32
            logits = torch.tensor(rng.normal(size=(T, n)), dtype=torch.float64, requires_grad=True)
            mt = torch.tensor(m)

            def f(z):
                return kl64(torch.softmax(z, -1).mean(0), mt, ALPHA)
            f(logits).backward()
            g = logits.grad.clone()
            eps = 1e-6
            num = torch.zeros_like(g)
            for i in rng.choice(T, 4, replace=False):
                for j in rng.choice(n, 4, replace=False):
                    e = torch.zeros_like(logits)
                    e[i, j] = eps
                    with torch.no_grad():
                        num[i, j] = (f(logits + e) - f(logits - e)) / (2 * eps)
            msk = num != 0
            fd.append(float((g[msk] - num[msk]).abs().max() / g.abs().max()))
    # (4) the training loss wrapper itself equals mean_l KL at window 1
    lg = [torch.randn(50, 16, requires_grad=True) for _ in range(3)]
    pr = torch.softmax(torch.randn(3, 16), -1)
    wrap = dipen_batch_loss(lg, ALPHA, prior=pr).item()
    direct = float(np.mean([dirichlet_kl(torch.softmax(l.detach(), -1).mean(0), pr[i], ALPHA).item()
                            for i, l in enumerate(lg)]))
    return {
        "n_trials": n_trials,
        "grad_closed_form_vs_autograd_float32_max_rel_err": max(rel1),
        "hessian_closed_form_vs_autograd_float64_max_rel_err": max(rel2),
        "chain_softmax_usage_kl_vs_finite_diff_float64_max_rel_err": max(fd),
        "training_wrapper_vs_direct_abs_diff": abs(wrap - direct),
    }


def check_bounds():
    mp.mp.dps = 50
    ys = [mp.mpf(10) ** e for e in np.linspace(-4, 6, 401)]
    ok1 = ok2 = True
    margin = mp.inf
    for y in ys:
        t1, t2 = mp.polygamma(1, y), mp.polygamma(2, y)
        ok1 &= t1 > 1 / y + 1 / (2 * y ** 2)
        ok2 &= -t2 < 1 / y ** 2 + 1 / y ** 3 + 1 / (2 * y ** 4)
        if y > mp.mpf(0.5):
            margin = min(margin, (t1 + (y - mp.mpf(0.5)) * t2) * 4 * y ** 4)
    return {"psi1_lower_bound_holds": bool(ok1), "minus_psi2_upper_bound_holds": bool(ok2),
            "min_of_4y4_h_half_for_y_gt_half": float(margin), "grid": "401 log-spaced points on [1e-4, 1e6], 50 digits"}


def x_star(b, a=ALPHA):
    """For b = alpha m < 1/2: the usage x above which g'' < 0 (None if h_b > 0 everywhere)."""
    h = lambda y: polygamma(1, y) + (y - b) * polygamma(2, y)
    ys = np.linspace(b + 1e-9, a, 20000)
    neg = np.where(h(ys) < 0)[0]
    if len(neg) == 0:
        return None
    i = neg[0]
    return brentq(h, ys[i - 1], ys[i]) / a


def observed_usage(bb, ft):
    """[L, N] max over final runs fine-tuned on ft (all conditions, val+test) of the usage."""
    best = None
    for f in glob.glob(os.path.join(HERE, "results", "final", bb, "*", "*", "*__ft-{}__*.json".format(ft))):
        with open(f) as fh:
            u = (json.load(fh).get("router") or {}).get("usage_per_layer")
        if u:
            u = np.asarray(u)
            best = u if best is None else np.maximum(best, u)
    return best


def check_priors():
    rows = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "fine_tune", "runs", "priors", "*.pt"))):
        m = torch.load(p, weights_only=True).double().numpy()
        b = ALPHA * m
        bad = np.argwhere(b < 0.5)
        xs = [x_star(float(b[l, j])) for l, j in bad]
        xs = [x for x in xs if x is not None]
        name = os.path.basename(p).rsplit("_", 1)[0]
        bb, ft = name.split("_", 1)
        obs = observed_usage(bb, ft)
        xs_all = [x_star(float(b[l, j])) for l, j in bad]
        n_viol = sum(1 for (l, j), x in zip(bad, xs_all) if x is not None and obs is not None and obs[l, j] > x)
        max_ratio = max((obs[l, j] / x for (l, j), x in zip(bad, xs_all) if x is not None and obs is not None), default=None)
        rows[name] = {"n_coords": int(b.size), "n_below_half": int(len(bad)),
                      "share_below_half": float(len(bad) / b.size),
                      "min_alpha_m": float(b.min()),
                      "min_x_star": float(min(xs)) if xs else None,
                      "ratio_min_x_star_to_m": float(min(x / (b[l, j] / ALPHA) for (l, j), x in zip(bad, xs))) if xs else None,
                      "n_observed_usage_above_x_star": int(n_viol),
                      "max_observed_over_x_star": None if max_ratio is None else float(max_ratio)}
    return rows


def max_observed_usage():
    """Largest single-expert usage observed on any eval set by any final run (router stats)."""
    best = {}
    for f in glob.glob(os.path.join(HERE, "results", "final", "*", "test", "*", "*.json")):
        with open(f) as fh:
            r = json.load(fh)
        u = (r.get("router") or {}).get("usage_per_layer")
        if u:
            bb = r["backbone"]
            best[bb] = max(best.get(bb, 0.0), float(np.max(u)))
    return best


def main():
    res = {"gradients": check_gradients(), "bounds": check_bounds(), "priors": check_priors(),
           "max_observed_usage": max_observed_usage()}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "theory_checks.json"), "w") as f:
        json.dump(res, f, indent=2)
    g, b = res["gradients"], res["bounds"]
    lines = ["# Appendix A verification (eval/theory_checks.py)", "",
             "## Gradients", ""] + ["- {}: {:.3g}".format(k, v) for k, v in g.items()] + [
             "", "## Polygamma bounds (50 digits)", ""] + ["- {}: {}".format(k, v) for k, v in b.items()] + [
             "", "## Priors: coordinates outside alpha m_j >= 1/2", "",
             "| prior | coords | alpha m < 1/2 | share | min alpha m | min x* | min x*/m | runs' usage > x* | max usage/x* |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["priors"].items():
        lines.append("| {} | {} | {} | {:.4f} | {:.3f} | {} | {} |".format(
            k, r["n_coords"], r["n_below_half"], r["share_below_half"], r["min_alpha_m"],
            "-" if r["min_x_star"] is None else "{:.4f}".format(r["min_x_star"]),
            "-" if r["ratio_min_x_star_to_m"] is None else "{:.1f}".format(r["ratio_min_x_star_to_m"]))
            + " {} | {} |".format(r["n_observed_usage_above_x_star"],
                                  "-" if r["max_observed_over_x_star"] is None else "{:.2f}".format(r["max_observed_over_x_star"])))
    lines += ["", "Max single-expert usage observed in any final run: " + json.dumps(res["max_observed_usage"])]
    with open(os.path.join(OUT, "theory_checks.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
