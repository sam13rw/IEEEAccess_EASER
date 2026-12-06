"""Stateless forward hooks that capture MoE router behavior during an eval pass.

Usage:
    collector = RouterStatsCollector(model, top_k=native_top_k)
    collector.attach()
    with torch.no_grad():
        for batch in prompts:
            model(**batch)          # hooks silently record routing probabilities
    stats = collector.compute()     # soft and hard per-layer routing metrics
    collector.detach()

The hooks listen on each MoE router scoring Linear: leaf name `gate` (Qwen/Huihui
`...mlp.gate`) or `gate_linear` (DeepSeek after MoEGate linearization,
`...mlp.gate.gate_linear`). They do NOT touch `gate_proj`. "Stateless" means each
hook just records what the current forward pass produced; accumulation lives in this
object, which you reset per model by creating a new collector.

When the router itself has a LoRA adapter attached (target_modules includes "gate"
or "gate_linear"), PEFT wraps the gate Linear in its own `lora.Linear` layer, which
does NOT subclass `torch.nn.Linear` -- it wraps the real (possibly 4-bit) Linear as
`.base_layer`. The forward hook still fires on the PEFT wrapper's `forward()` and
sees the *effective* post-LoRA router logits (base + lora_B(lora_A(x))*scaling),
which is exactly what we want to measure. `is_router_gate_module` recognizes both
plain and LoRA-wrapped gates so router stats keep working with or without the
router adapter.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, List

import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from moe_backbone_utils import is_router_gate_module  # noqa: E402


class RouterStatsCollector:
    def __init__(self, model, top_k: int):
        self.model = model
        self.top_k = int(top_k)
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1, got {}".format(top_k))
        self._handles = []
        self._layer_names: List[str] = []
        self._name_to_idx: Dict[str, int] = {}
        # accumulators, lazily sized once we see the first batch for a layer
        self._usage_sum: Dict[int, torch.Tensor] = {}
        self._entropy_sum: Dict[int, float] = {}
        self._token_count: Dict[int, int] = {}
        self._num_experts: Dict[int, int] = {}
        self._hard_assignment_sum: Dict[int, torch.Tensor] = {}
        # Optional flattened [B*T] token mask (1 = real token) set before a batched
        # forward so padding tokens are excluded from router statistics.
        self._token_mask: torch.Tensor = None

    def set_token_mask(self, attention_mask) -> None:
        """Register the attention mask for the next forward pass.

        Pass the [B, T] attention_mask used for an upcoming batched forward; padding
        tokens (mask == 0) are then dropped from the router accumulators. Call with None
        (or just don't call) for unpadded single-example passes.
        """
        if attention_mask is None:
            self._token_mask = None
        else:
            self._token_mask = attention_mask.reshape(-1).detach()

    def attach(self):
        for name, module in self.model.named_modules():
            if is_router_gate_module(name, module):
                idx = len(self._layer_names)
                self._name_to_idx[name] = idx
                self._layer_names.append(name)
                self._handles.append(module.register_forward_hook(self._make_hook(idx)))
        if not self._layer_names:
            print("WARNING: no MoE gate modules found; router stats will be empty.")
        return self

    def detach(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()
        return False

    def _make_hook(self, idx: int):
        def hook(_module, _inp, out):
            logits = out[0] if isinstance(out, (tuple, list)) else out
            probs = F.softmax(logits.float(), dim=-1).reshape(-1, logits.shape[-1])
            num_experts = int(logits.shape[-1])
            if self.top_k > num_experts:
                raise ValueError(
                    "top_k must satisfy K <= N; got K={} and N={}".format(
                        self.top_k, num_experts
                    )
                )
            # Drop padding rows when a matching token mask was registered.
            if self._token_mask is not None and self._token_mask.numel() == probs.shape[0]:
                keep = self._token_mask.to(probs.device).bool()
                probs = probs[keep]
            if probs.shape[0] == 0:
                return
            usage = probs.sum(dim=0).detach().cpu()
            topk_idx = torch.topk(
                probs, k=self.top_k, dim=-1, sorted=False
            ).indices
            hard_counts = torch.zeros(
                num_experts, dtype=torch.float64, device=probs.device
            )
            hard_counts.scatter_add_(
                0,
                topk_idx.reshape(-1),
                torch.ones(
                    topk_idx.numel(), dtype=torch.float64, device=probs.device
                ),
            )
            hard_counts = hard_counts.cpu()
            entropy = (-(probs * torch.log(probs + 1e-12)).sum(dim=-1)).sum().item()
            n = probs.shape[0]
            if idx not in self._usage_sum:
                self._usage_sum[idx] = usage
                self._entropy_sum[idx] = entropy
                self._token_count[idx] = n
                self._num_experts[idx] = logits.shape[-1]
                self._hard_assignment_sum[idx] = hard_counts
            else:
                self._usage_sum[idx] += usage
                self._entropy_sum[idx] += entropy
                self._token_count[idx] += n
                self._hard_assignment_sum[idx] += hard_counts
        return hook

    def compute(self) -> dict:
        entropy_per_layer, entropy_norm_per_layer, cv_per_layer = [], [], []
        hard_load_cv_per_layer = []
        unused_expert_fraction_per_layer = []
        max_to_mean_load_per_layer = []
        usage_per_layer = []
        num_experts = 0
        for idx in range(len(self._layer_names)):
            if idx not in self._token_count or self._token_count[idx] == 0:
                continue
            e = self._num_experts[idx]
            num_experts = e
            mean_usage = self._usage_sum[idx] / self._token_count[idx]  # [E], sums to 1
            usage_per_layer.append([float(x) for x in mean_usage.tolist()])
            mean_entropy = self._entropy_sum[idx] / self._token_count[idx]
            norm_entropy = mean_entropy / math.log(e) if e > 1 else 0.0
            mu = mean_usage.mean().item()
            cv = (mean_usage.std(unbiased=False).item() / mu) if mu > 0 else float("nan")
            hard_frequency = self._hard_assignment_sum[idx] / float(
                self._token_count[idx] * self.top_k
            )
            hard_mu = hard_frequency.mean().item()
            hard_cv = (
                hard_frequency.std(unbiased=False).item() / hard_mu
                if hard_mu > 0
                else float("nan")
            )
            unused_fraction = (
                (self._hard_assignment_sum[idx] == 0).float().mean().item()
            )
            max_to_mean = (
                hard_frequency.max().item() / hard_mu
                if hard_mu > 0
                else float("nan")
            )
            entropy_per_layer.append(mean_entropy)
            entropy_norm_per_layer.append(norm_entropy)
            cv_per_layer.append(cv)
            hard_load_cv_per_layer.append(hard_cv)
            unused_expert_fraction_per_layer.append(unused_fraction)
            max_to_mean_load_per_layer.append(max_to_mean)

        def _mean(xs):
            return float(sum(xs) / len(xs)) if xs else float("nan")

        return {
            "num_layers": len(entropy_per_layer),
            "num_experts": int(num_experts),
            "top_k": self.top_k,
            "entropy_per_layer": [float(x) for x in entropy_per_layer],
            "entropy_norm_per_layer": [float(x) for x in entropy_norm_per_layer],
            "cv_per_layer": [float(x) for x in cv_per_layer],
            "entropy_mean": _mean(entropy_per_layer),
            "entropy_norm_mean": _mean(entropy_norm_per_layer),
            "cv_mean": _mean(cv_per_layer),
            "hard_load_cv_per_layer": [float(x) for x in hard_load_cv_per_layer],
            "hard_load_cv_mean": _mean(hard_load_cv_per_layer),
            "unused_expert_fraction_per_layer": [
                float(x) for x in unused_expert_fraction_per_layer
            ],
            "unused_expert_fraction_mean": _mean(
                unused_expert_fraction_per_layer
            ),
            "max_to_mean_load_per_layer": [
                float(x) for x in max_to_mean_load_per_layer
            ],
            "max_to_mean_load_mean": _mean(max_to_mean_load_per_layer),
            # per-layer mean expert-usage vector (each row sums to 1 over N experts);
            # kept raw so downstream analysis can score it against any prior (e.g. the
            # KL-to-prior figures in analyze.py), not just the scalar summaries above.
            "usage_per_layer": usage_per_layer,
            # per-layer hard top-K assignment frequency f_j (each row sums to 1); added in
            # round 2 to check the f_j ~ pbar_j approximation of Appendix A against data.
            "hard_frequency_per_layer": [
                [float(x) for x in (self._hard_assignment_sum[idx]
                                    / float(self._token_count[idx] * self.top_k)).tolist()]
                for idx in range(len(self._layer_names))
                if idx in self._token_count and self._token_count[idx] > 0
            ],
        }
