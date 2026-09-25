"""Shared MoE backbone helpers used by fine_tune/ and eval/.

DeepSeekMoE (deepseek-ai/deepseek-moe-16b-base) uses a custom `MoEGate` whose
scoring projection is an `nn.Parameter`, not `nn.Linear`, and whose forward
returns `(topk_idx, topk_weight, aux_loss)` rather than router logits. That
breaks two assumptions shared by Qwen/Huihui in this repo:

  1. PEFT LoRA `target_modules` includes `"gate"` and expects a Linear.
  2. Eval router hooks (and the proposed-loss fallback) read Linear gate logits.

`linearize_deepseek_moe_gates` rewrites each MoEGate in-place so scoring goes
through an inner `nn.Linear` named `gate_linear` (path `...mlp.gate.gate_linear`).
LoRA should target `gate_linear` (not the outer MoEGate); use
`lora_target_modules_for_model` to adjust the shared config list. Hooks match both
`gate` (Qwen/Huihui) and `gate_linear` (DeepSeek).

It also patches `DeepseekMoE.forward` so training with `aux_loss_alpha=0` does not
crash on `AddAuxiliaryLoss.apply(y, None)`.
"""
from __future__ import annotations

import sys
import types
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# Leaf module names that hold MoE router scoring Linears after any backbone adaption.
GATE_LINEAR_LEAF_NAMES = frozenset({"gate", "gate_linear"})


def is_deepseek_moe_config(config) -> bool:
    model_type = getattr(config, "model_type", None)
    return model_type == "deepseek" and getattr(config, "n_routed_experts", None) is not None


def set_router_aux_loss(config, model, coef: float) -> None:
    """Disable/enable the backbone's built-in MoE load-balancing loss.

    Qwen caches `router_aux_loss_coef` on the module at construction; DeepSeek
    caches `aux_loss_alpha` as `MoEGate.alpha`. Set both config and live modules.
    """
    coef = float(coef)
    if hasattr(config, "router_aux_loss_coef"):
        config.router_aux_loss_coef = coef
    if hasattr(config, "aux_loss_alpha"):
        config.aux_loss_alpha = coef
    if model is None:
        return
    if hasattr(model.config, "router_aux_loss_coef"):
        model.config.router_aux_loss_coef = coef
    if hasattr(model.config, "aux_loss_alpha"):
        model.config.aux_loss_alpha = coef
    if hasattr(model, "router_aux_loss_coef"):
        model.router_aux_loss_coef = coef
    for module in model.modules():
        if module.__class__.__name__ == "MoEGate" and hasattr(module, "alpha"):
            module.alpha = coef


def _moe_gate_forward_with_linear(self, hidden_states):
    """MoEGate.forward that scores via the inner Linear submodule `self.gate_linear`."""
    bsz, seq_len, h = hidden_states.shape
    hidden_states = hidden_states.view(-1, h)
    # Inner Linear (possibly LoRA-wrapped) produces [T, n_routed_experts] logits.
    logits = self.gate_linear(hidden_states)

    if self.scoring_func == "softmax":
        scores = logits.softmax(dim=-1)
    else:
        raise NotImplementedError(
            "insupportable scoring function for MoE gating: {}".format(self.scoring_func)
        )

    topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

    if self.top_k > 1 and self.norm_topk_prob:
        denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
        topk_weight = topk_weight / denominator

    if self.training and self.alpha > 0.0:
        scores_for_aux = scores
        aux_topk = self.top_k
        topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
        if self.seq_aux:
            scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
            ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)
            ce.scatter_add_(
                1,
                topk_idx_for_aux_loss,
                torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device),
            ).div_(seq_len * aux_topk / self.n_routed_experts)
            aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
        else:
            mask_ce = F.one_hot(
                topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts
            )
            ce = mask_ce.float().mean(0)
            Pi = scores_for_aux.mean(0)
            fi = ce * self.n_routed_experts
            aux_loss = (Pi * fi).sum() * self.alpha
    else:
        aux_loss = None

    return topk_idx, topk_weight, aux_loss


def _resolve_add_auxiliary_loss(gate_module):
    """Fetch DeepSeek's AddAuxiliaryLoss from the trust_remote_code module."""
    gate_mod = sys.modules.get(type(gate_module).__module__)
    if gate_mod is None:
        return None
    return getattr(gate_mod, "AddAuxiliaryLoss", None)


def _deepseek_moe_forward_safe(self, hidden_states):
    """DeepseekMoE.forward that tolerates aux_loss=None (alpha == 0).

    Upstream always calls AddAuxiliaryLoss.apply(y, aux_loss) in training mode,
    which asserts on a scalar loss and crashes when MoEGate returns None because
    aux_loss_alpha was set to 0 (our default for clean CE / Di-Pen runs).
    """
    identity = hidden_states
    orig_shape = hidden_states.shape
    topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
    hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
    flat_topk_idx = topk_idx.view(-1)
    if self.training:
        hidden_states = hidden_states.repeat_interleave(self.num_experts_per_tok, dim=0)
        y = torch.empty_like(hidden_states)
        for i, expert in enumerate(self.experts):
            y[flat_topk_idx == i] = expert(hidden_states[flat_topk_idx == i])
        y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
        y = y.view(*orig_shape)
        if aux_loss is not None:
            AddAuxiliaryLoss = _resolve_add_auxiliary_loss(self.gate)
            if AddAuxiliaryLoss is not None:
                y = AddAuxiliaryLoss.apply(y, aux_loss)
    else:
        y = self.moe_infer(hidden_states, flat_topk_idx, topk_weight.view(-1, 1)).view(*orig_shape)
    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def patch_transformers_cache_for_deepseek() -> None:
    """Back-compat: DeepSeek modeling_deepseek.py (transformers~4.36) calls
    `past_key_values.get_usable_length(seq_length)`, which was removed from
    `DynamicCache` in newer transformers. Provide a shim so eval/generate works
    with the project env (transformers>=4.5x).
    """
    try:
        from transformers.cache_utils import Cache, DynamicCache
    except Exception:
        return

    def _get_usable_length(self, new_seq_length, layer_idx=0):
        previous = self.get_seq_length(layer_idx)
        # Newer Cache dropped get_max_length; get_max_cache_shape() returns -1 for
        # "unlimited" on DynamicCache — do NOT treat negatives as a real max.
        max_length = None
        if hasattr(self, "get_max_cache_shape"):
            try:
                max_length = self.get_max_cache_shape()
            except Exception:
                max_length = None
        if max_length is None and hasattr(self, "get_max_length"):
            try:
                max_length = self.get_max_length()
            except Exception:
                max_length = None
        if max_length is not None and max_length > 0 and previous + new_seq_length > max_length:
            return max_length - new_seq_length
        return previous

    for cls in (Cache, DynamicCache):
        if not hasattr(cls, "get_usable_length"):
            cls.get_usable_length = _get_usable_length


def linearize_deepseek_moe_gates(model) -> int:
    """Convert DeepSeek MoEGate Parameter projections into nn.Linear submodules.

    Also patches DeepseekMoE.forward so training with aux_loss_alpha=0 does not
    crash. Returns the number of gates converted (0 if not DeepSeek-MoE / already
    done). Safe to call on Qwen/Huihui (no-op).
    """
    converted = 0
    for module in model.modules():
        if module.__class__.__name__ == "DeepseekMoE" and not getattr(
            module, "_ieee_aux_loss_patched", False
        ):
            module.forward = types.MethodType(_deepseek_moe_forward_safe, module)
            module._ieee_aux_loss_patched = True

        if module.__class__.__name__ != "MoEGate":
            continue
        existing = getattr(module, "gate_linear", None)
        if isinstance(existing, nn.Linear):
            continue
        weight = getattr(module, "weight", None)
        if not isinstance(weight, nn.Parameter):
            continue

        linear = nn.Linear(module.gating_dim, module.n_routed_experts, bias=False)
        with torch.no_grad():
            linear.weight.copy_(weight.data)
        linear = linear.to(device=weight.device, dtype=weight.dtype)

        # Drop the Parameter so state_dict / PEFT see only the Linear weights.
        del module._parameters["weight"]
        module.gate_linear = linear
        module.forward = types.MethodType(_moe_gate_forward_with_linear, module)
        converted += 1
    return converted


def model_has_gate_linear(model) -> bool:
    for name, _ in model.named_modules():
        if name.split(".")[-1] == "gate_linear":
            return True
    return False


def lora_target_modules_for_model(model, target_modules: Sequence[str]) -> List[str]:
    """Adjust shared LoRA target list for the loaded backbone.

    DeepSeek's outer MoEGate is still named `gate` but is not an nn.Linear; PEFT
    would error if we keep `"gate"` in target_modules. After linearization the
    trainable router is `gate_linear`.
    """
    targets = list(target_modules)
    if model_has_gate_linear(model):
        targets = [t for t in targets if t != "gate"]
        if "gate_linear" not in targets:
            targets.append("gate_linear")
    return targets


def is_gate_linear(module) -> bool:
    """True for plain nn.Linear gates and PEFT-wrapped (LoRA) gate layers."""
    if isinstance(module, nn.Linear):
        return True
    base = getattr(module, "base_layer", None)
    return isinstance(base, nn.Linear)


def is_router_gate_module(name: str, module) -> bool:
    """True if this named module is a MoE router scoring Linear (any backbone)."""
    return name.split(".")[-1] in GATE_LINEAR_LEAF_NAMES and is_gate_linear(module)


def is_router_lora_param_name(param_name: str) -> bool:
    """True if a PEFT parameter name belongs to a LoRA adapter on the MoE router gate.

    PEFT names router LoRA weights like
    '...mlp.gate.lora_A.default.weight' (Qwen/Huihui) or
    '...mlp.gate.gate_linear.lora_A.default.weight' (DeepSeek, post-linearization).
    In both cases the leaf module immediately preceding the 'lora_A'/'lora_B'
    component is 'gate' or 'gate_linear'. Used to give the router a separate
    (much lower) learning rate than the rest of the LoRA-adapted modules: the
    router is the most sensitive part of an MoE and the same aggressive LR that
    is fine for attention/expert-FFN LoRA weights can destabilize routing and
    cause catastrophic forgetting of general routing behavior within a single
    short, narrow fine-tune (see fine_tune/README.md).
    """
    parts = param_name.split(".")
    for i, p in enumerate(parts):
        if p.startswith("lora_"):
            return i > 0 and parts[i - 1] in GATE_LINEAR_LEAF_NAMES
    return False


def supports_output_router_logits(model) -> bool:
    """Whether calling forward(..., output_router_logits=True) is safe."""
    # Walk to the underlying HF causal LM (unwrap PEFT).
    base = model
    for attr in ("get_base_model",):
        if hasattr(base, attr):
            try:
                base = base.get_base_model()
            except Exception:
                pass
    if hasattr(base, "model") and hasattr(base, "config"):
        # PeftModel -> base_model.model is often the causal LM
        pass
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "output_router_logits"):
        return True
    # DeepSeek custom code has no such flag.
    return getattr(getattr(model, "config", None), "model_type", None) != "deepseek"
