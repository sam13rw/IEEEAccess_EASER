"""Training objectives: CE, Switch load balancing, and Di-Pen (Dirichlet prior on routing).

Loss modes (all share CE and the SAME router-usage estimator):

  ce             L_CE
  switch         L_CE + lambda_sw * mean_l [ N * sum_j f_j * pbar_j ]
  dipen_uniform  L_CE + lambda(s) * mean_l KL[ Dir(alpha * pbar) || Dir(alpha * u) ]
  dipen_anchor   L_CE + lambda(s) * mean_l KL[ Dir(alpha * pbar) || Dir(alpha * m_l) ]
  dipen_token    L_CE + lambda(s) * mean_l mean_i KL[ Dir(alpha * p_i) || Dir(alpha * p0_i) ]

Notation (paper Sec. II-C): i token, j routed expert, N routed experts, K experts per
token, l MoE layer, p_ij softmax router probability over the N routed experts (no top-K
renormalisation), pbar the windowed batch usage, u = 1/N, m_l the base model's usage
on the fine-tuning train set (empirical-Bayes prior mean), p0_i the base model's
routing distribution of token i (reference forward with the adapter disabled),
lambda(s) = lambda_base * min(1, s / ramp_steps).

Both Dirichlets in every KL have the SAME total concentration alpha, so the KL is
exactly zero when the routing matches the prior mean and positive otherwise (unique
minimiser at the prior mean; no additive constant). No value clipping and no hidden
normalisation are applied.

Windowed usage estimator (shared by switch and all dipen_* batch modes): the VALUE of
pbar is the mean soft usage over the current microbatch plus the previous W-1
microbatches (detached); its GRADIENT flows through the current microbatch mean only
(straight-through), so the restoring force is evaluated at a low-noise usage estimate
while keeping the per-step gradient scale of a single-microbatch loss. Hard top-K
frequencies f_j (switch) use the same window and are always detached.
"""
from __future__ import annotations

import os
import sys
from collections import deque
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from moe_backbone_utils import is_router_gate_module, supports_output_router_logits  # noqa: E402

LOSS_MODES = ("ce", "switch", "dipen_uniform", "dipen_anchor", "dipen_token")
ROUTER_MODES = ("switch", "dipen_uniform", "dipen_anchor", "dipen_token")
DIPEN_MODES = ("dipen_uniform", "dipen_anchor", "dipen_token")
_PROB_FLOOR = 1e-8


# --------------------------------------------------------------------------- math
def dirichlet_kl(p: torch.Tensor, q: torch.Tensor, alpha: float) -> torch.Tensor:
    """KL[ Dir(alpha * p) || Dir(alpha * q) ] over the last dim (float32).

    General closed form (a = alpha p, b = alpha q):
      ln G(sum a) - ln G(sum b) + sum_j ln G(b_j)/G(a_j)
      + sum_j (a_j - b_j) [psi(a_j) - psi(sum a)].
    With p and q on the simplex the first two terms cancel (both totals = alpha).
    """
    a = float(alpha) * p.float()
    b = float(alpha) * q.float()
    sa = a.sum(-1)
    sb = b.sum(-1)
    return (
        torch.lgamma(sa)
        - torch.lgamma(sb)
        + (torch.lgamma(b) - torch.lgamma(a)).sum(-1)
        + ((a - b) * (torch.digamma(a) - torch.digamma(sa).unsqueeze(-1))).sum(-1)
    )


def ramp_weight(lambda_base: float, step: int, ramp_steps: int) -> float:
    if ramp_steps <= 0:
        return float(lambda_base)
    return float(lambda_base) * min(1.0, float(step) / float(ramp_steps))


# ------------------------------------------------------------- usage estimator
class UsageWindow:
    """Windowed per-layer expert-usage estimator shared by switch and Di-Pen.

    window=1 reproduces the plain per-microbatch statistics exactly.
    """

    def __init__(self, window: int = 1):
        if int(window) < 1:
            raise ValueError("usage window must be >= 1")
        self.window = int(window)
        self._hist: Dict[int, deque] = {}
        self._pending: Dict[int, tuple] = {}

    def estimate(self, layer: int, probs: torch.Tensor, top_k: Optional[int] = None):
        """probs: [T_cur, N] softmax over routed experts for the valid tokens.

        Returns (pbar, f, T_window): pbar has window value and current-microbatch
        gradient; f is the detached hard top-K frequency (None if top_k is None).
        """
        t_cur = probs.shape[0]
        n = probs.shape[-1]
        soft_cur = probs.sum(0)
        hard_cur = None
        if top_k is not None:
            idx = torch.topk(probs.detach(), k=int(top_k), dim=-1, sorted=False).indices
            hard_cur = torch.zeros(n, dtype=torch.float32, device=probs.device)
            hard_cur.scatter_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=probs.device))
        hist = self._hist.get(layer)
        soft_hist = torch.zeros(n, dtype=torch.float32, device=probs.device)
        hard_hist = torch.zeros(n, dtype=torch.float32, device=probs.device)
        t_hist = 0
        if hist:
            for s, h, t in hist:
                soft_hist = soft_hist + s.to(probs.device)
                if h is not None:
                    hard_hist = hard_hist + h.to(probs.device)
                t_hist += t
        t_win = t_hist + t_cur
        cur_mean = soft_cur / float(t_cur)
        value = (soft_hist + soft_cur.detach()) / float(t_win)
        pbar = value + (cur_mean - cur_mean.detach())
        f = None
        if hard_cur is not None:
            f = ((hard_hist + hard_cur) / float(t_win * int(top_k))).detach()
        self._pending[layer] = (
            soft_cur.detach(),
            hard_cur.detach() if hard_cur is not None else None,
            t_cur,
        )
        return pbar, f, t_win

    def commit(self) -> None:
        """Push the current microbatch into the history (call once per microbatch)."""
        if self.window > 1:
            for layer, item in self._pending.items():
                dq = self._hist.setdefault(layer, deque(maxlen=self.window - 1))
                dq.append(item)
        self._pending = {}


# ------------------------------------------------------------- router capture
def _as_layer_list(router_logits) -> List[torch.Tensor]:
    if isinstance(router_logits, torch.Tensor):
        return [router_logits]
    if isinstance(router_logits, (list, tuple)):
        return [x for x in router_logits if x is not None]
    raise TypeError("router_logits must be a Tensor or a list/tuple of Tensors")


def _valid_probs(logits: torch.Tensor, flat_mask: Optional[torch.Tensor]) -> torch.Tensor:
    n = int(logits.shape[-1])
    flat = logits.float().reshape(-1, n)
    if flat_mask is not None:
        if flat_mask.numel() != flat.shape[0]:
            raise RuntimeError(
                "router logits have {} rows but the attention mask has {} tokens".format(
                    flat.shape[0], flat_mask.numel()
                )
            )
        flat = flat[flat_mask.to(flat.device)]
    return F.softmax(flat, dim=-1)


class _RouterLogitsHookCapture:
    """Collect gate logits during a forward (DeepSeek exposes no router_logits)."""

    def __init__(self, model):
        self.logits: List[torch.Tensor] = []
        self._handles = []
        for name, module in model.named_modules():
            if is_router_gate_module(name, module):
                self._handles.append(module.register_forward_hook(self._hook))

    def _hook(self, _module, _inp, out):
        self.logits.append(out[0] if isinstance(out, (tuple, list)) else out)

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def forward_with_router(model, batch: dict, want_router: bool):
    """Run the model; return (outputs, list of per-layer router logits or None)."""
    if not want_router:
        return model(**batch), None
    native = supports_output_router_logits(model)
    capture = None if native else _RouterLogitsHookCapture(model)
    try:
        outputs = model(**batch, output_router_logits=True) if native else model(**batch)
    finally:
        hooked = capture.logits if capture is not None else []
        if capture is not None:
            capture.close()
    rl = getattr(outputs, "router_logits", None)
    layers = _as_layer_list(rl) if rl is not None else list(hooked)
    return outputs, layers


# ------------------------------------------------------------- objectives
def switch_load_balancing_loss(
    router_logits, top_k: int, attention_mask: Optional[torch.Tensor] = None,
    window: Optional[UsageWindow] = None,
) -> torch.Tensor:
    """mean_l [ N * sum_j f_j * pbar_j ] with the shared (windowed) usage estimator."""
    layers = _as_layer_list(router_logits)
    if not layers:
        raise RuntimeError("Switch loss received no router logits")
    win = window if window is not None else UsageWindow(1)
    flat_mask = attention_mask.reshape(-1).bool() if attention_mask is not None else None
    out, detached = [], []
    for l, logits in enumerate(layers):
        n = int(logits.shape[-1])
        if not (1 <= int(top_k) <= n):
            raise ValueError(
                "top_k must satisfy 1 <= K <= N; got K={} and N={} at layer {}".format(top_k, n, l)
            )
        if not logits.requires_grad:
            detached.append(l)
        probs = _valid_probs(logits, flat_mask)
        if probs.shape[0] == 0:
            continue
        pbar, f, _ = win.estimate(l, probs, top_k)
        out.append(float(n) * torch.sum(f * pbar))
    if torch.is_grad_enabled() and detached:
        raise RuntimeError(
            "Switch router logits are detached at layer(s) {}; use non-reentrant "
            "checkpointing".format(detached)
        )
    if not out:
        raise RuntimeError("Switch loss had no valid non-padding router tokens")
    if window is None:
        win.commit()
    return torch.stack(out).mean()


def dipen_batch_loss(
    router_logits, alpha: float, attention_mask: Optional[torch.Tensor] = None,
    prior: Optional[torch.Tensor] = None, window: Optional[UsageWindow] = None,
) -> torch.Tensor:
    """mean_l KL[ Dir(alpha pbar_l) || Dir(alpha m_l) ]; prior=None means m_l = u."""
    layers = _as_layer_list(router_logits)
    if not layers:
        raise RuntimeError("Di-Pen received no router logits")
    win = window if window is not None else UsageWindow(1)
    flat_mask = attention_mask.reshape(-1).bool() if attention_mask is not None else None
    out = []
    for l, logits in enumerate(layers):
        probs = _valid_probs(logits, flat_mask)
        if probs.shape[0] == 0:
            continue
        n = probs.shape[-1]
        pbar, _, _ = win.estimate(l, probs, None)
        pbar = pbar.clamp_min(_PROB_FLOOR)
        if prior is None:
            m = torch.full((n,), 1.0 / n, device=pbar.device)
        else:
            m = prior[l].to(pbar.device).float()
        out.append(dirichlet_kl(pbar, m, alpha))
    if not out:
        raise RuntimeError("Di-Pen had no valid non-padding router tokens")
    if window is None:
        win.commit()
    val = torch.stack(out).mean()
    if not torch.isfinite(val):
        raise FloatingPointError("Di-Pen batch KL is not finite: {}".format(val.item()))
    return val


def dipen_token_loss(
    router_logits, ref_logits, alpha: float, attention_mask: Optional[torch.Tensor] = None,
    smoothing: float = 1e-2,
) -> torch.Tensor:
    """mean_l mean_i KL[ Dir(alpha p_i) || Dir(alpha p0_i) ] (p0 from the base router).

    Both distributions are mixed with the uniform distribution with weight `smoothing`
    (an additive pseudo-count) so the trigamma barrier stays finite for experts the
    base router assigns ~0 probability.
    """
    layers = _as_layer_list(router_logits)
    refs = _as_layer_list(ref_logits)
    if len(layers) != len(refs) or not layers:
        raise RuntimeError(
            "token anchor needs matching router/reference layers ({} vs {})".format(
                len(layers), len(refs)
            )
        )
    flat_mask = attention_mask.reshape(-1).bool() if attention_mask is not None else None
    out = []
    for logits, ref in zip(layers, refs):
        p = _valid_probs(logits, flat_mask)
        if p.shape[0] == 0:
            continue
        p0 = _valid_probs(ref.detach(), flat_mask)
        n = p.shape[-1]
        eps = float(smoothing)
        p = (1.0 - eps) * p + eps / n
        p0 = (1.0 - eps) * p0 + eps / n
        out.append(dirichlet_kl(p, p0, alpha).mean())
    val = torch.stack(out).mean()
    if not torch.isfinite(val):
        raise FloatingPointError("Di-Pen token KL is not finite: {}".format(val.item()))
    return val


@torch.no_grad()
def usage_diagnostics(router_logits, attention_mask, top_k: int) -> Dict[str, float]:
    """Per-step routing diagnostics (mean over layers): soft-usage CV, hard-load CV,
    normalised token entropy, top-K mass."""
    flat_mask = attention_mask.reshape(-1).bool() if attention_mask is not None else None
    cv, hcv, ent, topm = [], [], [], []
    for logits in _as_layer_list(router_logits):
        p = _valid_probs(logits.detach(), flat_mask)
        if p.shape[0] == 0:
            continue
        n = p.shape[-1]
        u = p.mean(0)
        cv.append((u.std(unbiased=False) / u.mean()).item())
        idx = torch.topk(p, k=int(top_k), dim=-1).indices
        h = torch.bincount(idx.reshape(-1), minlength=n).float()
        hcv.append((h.std(unbiased=False) / h.mean()).item())
        ent.append((-(p * p.clamp_min(1e-12).log()).sum(-1).mean() / torch.log(torch.tensor(float(n)))).item())
        topm.append(torch.topk(p, k=int(top_k), dim=-1).values.sum(-1).mean().item())
    k = max(1, len(cv))
    return {
        "usage_cv": sum(cv) / k, "hard_load_cv": sum(hcv) / k,
        "entropy_norm": sum(ent) / k, "topk_mass": sum(topm) / k,
    }


def compute_loss(
    model, batch: dict, mode: str, loss_cfg: dict, global_step: int,
    window: Optional[UsageWindow] = None, prior: Optional[torch.Tensor] = None,
    diagnostics: bool = False,
) -> Dict[str, torch.Tensor]:
    """Return dict(total, ce, reg, weight, n_tokens[, diag]) for one microbatch.

    `reg` is the UNWEIGHTED regulariser value (switch raw loss or Di-Pen KL); the
    applied weight is `weight` (lambda_sw, or the ramped lambda(s) for Di-Pen).
    """
    if mode not in LOSS_MODES:
        raise ValueError("unknown loss mode: {}".format(mode))
    mask = batch.get("attention_mask")
    want_router = mode in ROUTER_MODES or diagnostics

    ref_logits = None
    if mode == "dipen_token":
        with torch.no_grad(), model.disable_adapter():
            _, ref_logits = forward_with_router(model, batch, True)
        ref_logits = [r.detach() for r in ref_logits]

    outputs, router_logits = forward_with_router(model, batch, want_router)
    ce = outputs.loss
    n_tokens = int(mask.sum().item()) if (mask is not None and diagnostics) else -1
    result = {"ce": ce, "n_tokens": n_tokens}

    if want_router and not router_logits:
        raise RuntimeError("{} needs router logits but none were captured".format(mode))
    if mode in ROUTER_MODES and torch.is_grad_enabled():
        if not all(getattr(x, "requires_grad", False) for x in router_logits):
            raise RuntimeError(
                "router logits are detached; the {} regulariser would have zero gradient "
                "(use non-reentrant gradient checkpointing)".format(mode)
            )
        n_layers = loss_cfg.get("num_moe_layers")
        if n_layers is not None and len(router_logits) != int(n_layers):
            raise RuntimeError(
                "MoE-layer mismatch: configured {} layers, captured {}".format(n_layers, len(router_logits))
            )

    if mode == "ce":
        reg = None
        weight = 0.0
    elif mode == "switch":
        reg = switch_load_balancing_loss(router_logits, int(loss_cfg["top_k"]), mask, window)
        weight = float(loss_cfg["lambda_switch"])
    else:
        weight = ramp_weight(loss_cfg["lambda_base"], global_step, int(loss_cfg["ramp_steps"]))
        alpha = float(loss_cfg["alpha"])
        if mode == "dipen_uniform":
            reg = dipen_batch_loss(router_logits, alpha, mask, None, window)
        elif mode == "dipen_anchor":
            if prior is None:
                raise RuntimeError("dipen_anchor needs the base-usage prior tensor")
            reg = dipen_batch_loss(router_logits, alpha, mask, prior, window)
        else:
            reg = dipen_token_loss(
                router_logits, ref_logits, alpha, mask, float(loss_cfg.get("token_smoothing", 1e-2))
            )

    total = ce if reg is None else ce + (weight * reg).to(ce.dtype)
    result.update({"total": total, "reg": None if reg is None else reg.detach(), "weight": weight})
    if diagnostics and router_logits:
        result["diag"] = usage_diagnostics(router_logits, mask, int(loss_cfg["top_k"]))
    return result
