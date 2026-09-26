"""Loss functions for fine-tuning.

Three conditions:
  - "ce"       : plain cross-entropy language-modeling loss (the model's built-in loss).
  - "switch"   : CE + a shared top-k Switch-style load-balancing objective.
  - "proposed" : CE + a Dirichlet-style expert-diversity penalty on the MoE router
                 probabilities, linearly ramped over `ramp_steps` and weighted by
                 `w_dir_base`.

Single-dataset mode only (each training run uses exactly one dataset).
Router logits are read natively from the model output (output_router_logits=True)
when available (Qwen/Huihui). For DeepSeekMoE, which does not expose router_logits,
a forward-hook fallback captures logits from the linearized MoE gate Linears.
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from moe_backbone_utils import is_router_gate_module, supports_output_router_logits  # noqa: E402


_WARNED = {"no_router": False, "detached_router": False, "alpha_lt_k": False}


def switch_load_balancing_loss(
    router_logits,
    top_k: int,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return the raw shared top-k Switch loss, averaged over non-empty layers.

    For each layer, with ``N`` routed experts and ``T`` valid tokens:

      f_i = sum_t 1[i in topk(t)] / (T * K)
      P_i = sum_t softmax(logits[t])_i / T
      L_layer = N * sum_i f_i * P_i

    Probabilities and the loss are computed in float32. Hard top-k frequencies
    are detached by construction; gradients flow only through ``P_i``.
    """
    if isinstance(router_logits, torch.Tensor):
        layers = [router_logits]
    elif isinstance(router_logits, (list, tuple)):
        layers = [x for x in router_logits if x is not None]
    else:
        raise TypeError("router_logits must be a Tensor or a list/tuple of Tensors")
    if not layers:
        raise RuntimeError("Switch loss received no router logits")

    k_select = int(top_k)
    flat_mask = attention_mask.reshape(-1).bool() if attention_mask is not None else None
    layer_losses = []
    detached_layers = []

    for layer_idx, logits in enumerate(layers):
        if not isinstance(logits, torch.Tensor):
            raise TypeError("router_logits[{}] is not a Tensor".format(layer_idx))
        if logits.ndim < 2:
            raise ValueError(
                "router_logits[{}] must have at least 2 dimensions, got {}".format(
                    layer_idx, tuple(logits.shape)
                )
            )
        num_experts = int(logits.shape[-1])
        if k_select < 1 or k_select > num_experts:
            raise ValueError(
                "top_k must satisfy 1 <= K <= N; got K={} and N={} at layer {}".format(
                    k_select, num_experts, layer_idx
                )
            )

        flat_logits = logits.float().reshape(-1, num_experts)
        if flat_mask is not None and flat_mask.numel() == flat_logits.shape[0]:
            flat_logits = flat_logits[flat_mask.to(flat_logits.device)]
        if flat_logits.shape[0] == 0:
            continue

        if not logits.requires_grad:
            detached_layers.append(layer_idx)
        probs = F.softmax(flat_logits, dim=-1)
        topk_idx = torch.topk(probs, k=k_select, dim=-1, sorted=False).indices
        hard_counts = torch.zeros(
            num_experts, dtype=torch.float32, device=probs.device
        )
        hard_counts.scatter_add_(
            0,
            topk_idx.reshape(-1),
            torch.ones(topk_idx.numel(), dtype=torch.float32, device=probs.device),
        )
        token_count = flat_logits.shape[0]
        f_i = (hard_counts / float(token_count * k_select)).detach()
        p_i = probs.mean(dim=0)
        layer_losses.append(float(num_experts) * torch.sum(f_i * p_i))

    if not layer_losses:
        raise RuntimeError("Switch loss had no valid non-padding router tokens")
    if torch.is_grad_enabled() and detached_layers:
        raise RuntimeError(
            "Switch router logits are detached at layer(s) {} and cannot provide "
            "gradients; use non-reentrant checkpointing or disable checkpointing for "
            "hook capture".format(detached_layers)
        )
    return torch.stack(layer_losses).mean()


def _dirichlet_penalty_raw(
    probs: torch.Tensor, alpha_t: torch.Tensor, eps: float
) -> torch.Tensor:
    """Per-row R(p) (summed over the expert dim, not yet averaged over tokens)."""
    ap = torch.clamp(alpha_t * probs, min=eps)
    k = ap.size(-1)
    digamma_alpha = torch.digamma(alpha_t)
    term1 = torch.lgamma(ap).sum(dim=-1) - k * torch.lgamma(alpha_t)
    term2 = ((ap - alpha_t) * (torch.digamma(ap) - digamma_alpha)).sum(dim=-1)
    return term1 + term2


def dirichlet_penalty_from_probs(
    router_probs: torch.Tensor,
    alpha: float,
    eps: float = 1e-8,
    normalize: str = "num_experts_sq",
) -> torch.Tensor:
    """R(p) regularizer pulling routing toward a symmetric Dirichlet(alpha) prior.

    router_probs: tensor whose last dim indexes experts (softmax over experts).

    The raw penalty grows steeply with the number of experts k (roughly O(k^2) even at
    uniform routing), so its magnitude is not comparable across backbones with different
    expert counts (e.g. k=4 vs k=60). `normalize` rescales it into a k-independent range
    so a single `w_dir_base`/`penalty_clip` behaves consistently across backbones:

      - "num_experts_sq" (default): divide by k**2  (empirically equalizes k=4 and k=60)
      - "num_experts":              divide by k
      - "uniform":                  divide by the penalty at the uniform distribution
      - "none":                     no rescaling (legacy behavior)

    Returns a scalar (mean over all non-expert dims, then rescaled).
    """
    probs = router_probs.float()
    alpha_t = torch.as_tensor(alpha, dtype=probs.dtype, device=probs.device)
    k = probs.size(-1)
    raw = _dirichlet_penalty_raw(probs, alpha_t, eps).mean()

    if normalize in (None, "none"):
        return raw
    if normalize == "num_experts":
        return raw / float(k)
    if normalize == "num_experts_sq":
        return raw / float(k * k)
    if normalize == "uniform":
        uni = torch.full((1, k), 1.0 / k, dtype=probs.dtype, device=probs.device)
        denom = float(_dirichlet_penalty_raw(uni, alpha_t, eps).item())
        if abs(denom) < eps:
            return raw
        return raw / denom
    raise ValueError("unknown penalty normalize mode: {}".format(normalize))


def _router_logits_from_output(outputs) -> Optional[List[torch.Tensor]]:
    rl = getattr(outputs, "router_logits", None)
    if rl is None and isinstance(outputs, dict):
        rl = outputs.get("router_logits", None)
    if rl is None:
        return None
    if isinstance(rl, (list, tuple)):
        return [x for x in rl if x is not None]
    return [rl]


class _RouterLogitsHookCapture:
    """Collect Linear-gate logits during a forward (DeepSeek / no router_logits)."""

    def __init__(self, model):
        self.logits: List[torch.Tensor] = []
        self._handles = []
        for name, module in model.named_modules():
            if is_router_gate_module(name, module):
                self._handles.append(module.register_forward_hook(self._make_hook()))

    def _make_hook(self):
        def hook(_module, _inp, out):
            logits = out[0] if isinstance(out, (tuple, list)) else out
            # Keep the tensor in the graph so the Dirichlet penalty can train the gate.
            self.logits.append(logits)
        return hook

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []


def compute_loss(
    model,
    batch: dict,
    mode: str,
    loss_cfg: dict,
    global_step: int,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Returns ``(total_loss, ce_loss, raw_auxiliary_loss_or_None)``.

    `attention_mask` (the [B, T] real-vs-padding mask fed to the model) is used to
    drop padded positions from the Dirichlet penalty. The router fires on every
    position regardless of the CE label mask, so without this, padded rows (which
    are architecture-dependent noise, not real routing decisions) dilute/contaminate
    the penalty signal. If not passed explicitly, falls back to batch["attention_mask"].
    """
    if mode not in ("ce", "switch", "proposed"):
        raise ValueError("unknown loss mode: {}".format(mode))
    needs_router = mode in ("switch", "proposed")
    capture = None
    if needs_router:
        # Prefer native router_logits when the backbone supports them; otherwise the
        # hook capture below fills in (DeepSeek after MoEGate linearization).
        capture = _RouterLogitsHookCapture(model)

    try:
        if needs_router and supports_output_router_logits(model):
            outputs = model(**batch, output_router_logits=True)
        else:
            outputs = model(**batch)
    finally:
        hooked = capture.logits if capture is not None else []
        if capture is not None:
            capture.close()

    ce_loss = outputs.loss
    if mode == "ce":
        return ce_loss, ce_loss, None

    router_logits = _router_logits_from_output(outputs)
    if not router_logits and hooked:
        router_logits = hooked
    if not router_logits:
        if mode == "switch":
            raise RuntimeError(
                "Switch loss captured no router logits; refusing to continue as CE-only"
            )
        if not _WARNED["no_router"]:
            print("WARNING: no router_logits exposed by model; proposed penalty is INACTIVE.")
            _WARNED["no_router"] = True
        return ce_loss, ce_loss, None

    # Guard against the silent failure mode where router_logits are detached from the
    # autograd graph (e.g. reentrant gradient checkpointing): the penalty would then
    # contribute ZERO gradient and 'proposed' would be identical to 'ce'.
    if torch.is_grad_enabled():
        if mode == "switch" and not all(
            getattr(x, "requires_grad", False) for x in router_logits
        ):
            raise RuntimeError(
                "Switch router logits are detached; refusing a zero-gradient Switch loss. "
                "Use non-reentrant checkpointing or disable checkpointing for DeepSeek hooks."
            )
        if (
            mode == "proposed"
            and not any(getattr(x, "requires_grad", False) for x in router_logits)
            and not _WARNED["detached_router"]
        ):
            print(
                "WARNING: router_logits do not require grad; proposed penalty gradient is "
                "ZERO (proposed == ce). Enable non-reentrant gradient checkpointing "
                "(use_reentrant=False)."
            )
            _WARNED["detached_router"] = True

    mask = attention_mask if attention_mask is not None else batch.get("attention_mask")
    if mode == "switch":
        expected_num_layers = loss_cfg.get("num_moe_layers")
        if expected_num_layers is not None and len(router_logits) != int(expected_num_layers):
            raise RuntimeError(
                "Switch MoE-layer mismatch: configured {} layers, captured {}".format(
                    expected_num_layers, len(router_logits)
                )
            )
        raw_switch = switch_load_balancing_loss(
            router_logits,
            top_k=int(loss_cfg["top_k"]),
            attention_mask=mask,
        )
        expected_num_experts = loss_cfg.get("num_experts")
        if expected_num_experts is not None:
            observed = {int(x.shape[-1]) for x in router_logits}
            if observed != {int(expected_num_experts)}:
                raise RuntimeError(
                    "Switch routed-expert mismatch: configured N={}, observed N={} in router "
                    "logits".format(expected_num_experts, sorted(observed))
                )
        weighted = float(loss_cfg["lambda_switch"]) * raw_switch
        total = ce_loss + weighted.to(ce_loss.dtype)
        return total, ce_loss, raw_switch.detach()

    alpha = float(loss_cfg["alpha"])
    w_dir_base = float(loss_cfg["w_dir_base"])
    ramp_steps = int(loss_cfg["ramp_steps"])
    clip = float(loss_cfg.get("penalty_clip", 1.0))
    normalize = loss_cfg.get("penalty_normalize", "num_experts_sq")

    ramp = min(1.0, global_step / float(ramp_steps)) if ramp_steps > 0 else 1.0
    w_dir = w_dir_base * ramp

    flat_mask = mask.reshape(-1).bool() if mask is not None else None

    layer_pens = []
    for logits in router_logits:
        k = logits.shape[-1]
        # Theorem 2 (Dirichlet-guided Regularizer, paper) only proves strong convexity
        # of R(p) for alpha >= k; below that, alpha*p_ij collapses toward the Gamma/
        # digamma singularity at 0 and the penalty has no correctness guarantee.
        if alpha < k and not _WARNED["alpha_lt_k"]:
            print(
                "WARNING: proposed_loss alpha={} < num_experts={}; the Dirichlet penalty's "
                "strong-convexity guarantee (Theorem 2) does not hold in this regime and "
                "Gamma/digamma are evaluated near their singularity at 0. Increase alpha "
                "to >= {} in experiment_config.json.".format(alpha, k, k)
            )
            _WARNED["alpha_lt_k"] = True

        flat_logits = logits.float().reshape(-1, k)
        if flat_mask is not None and flat_mask.numel() == flat_logits.shape[0]:
            flat_logits = flat_logits[flat_mask.to(flat_logits.device)]
        if flat_logits.shape[0] == 0:
            continue
        probs = F.softmax(flat_logits, dim=-1)
        pen = dirichlet_penalty_from_probs(probs, alpha, normalize=normalize)
        if torch.isnan(pen) or torch.isinf(pen):
            continue
        layer_pens.append(torch.clamp(pen, max=clip))

    if not layer_pens:
        return ce_loss, ce_loss, None

    penalty = torch.stack(layer_pens).mean()
    total = ce_loss + (w_dir * penalty).to(ce_loss.dtype)
    return total, ce_loss, penalty.detach()
