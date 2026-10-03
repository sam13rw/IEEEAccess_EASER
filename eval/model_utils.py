"""Model + tokenizer loading for evaluation.

Loads the 4-bit base MoE model on the single visible GPU and optionally attaches a
trained LoRA adapter (PEFT). Used for both answer scoring and router-stat collection.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    BitsAndBytesConfig,
)
from peft import PeftModel

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from moe_backbone_utils import (  # noqa: E402
    linearize_deepseek_moe_gates,
    patch_transformers_cache_for_deepseek,
)


def _quant_config(compute_dtype=torch.bfloat16) -> BitsAndBytesConfig:
    # Same NF4 QLoRA path as fine_tune: needed so deepseekmoe-16B fits a 24GB 4090.
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def _patch_legacy_cache_api():
    """DeepSeekMoE's remote modeling code calls Cache methods that newer transformers
    removed. For the dynamic cache used in generation their old meaning was: tokens seen
    = cached length, usable length = cached length, max length = None (unbounded)."""
    from transformers.cache_utils import Cache  # noqa: PLC0415

    if not hasattr(Cache, "seen_tokens"):
        Cache.seen_tokens = property(lambda self: self.get_seq_length())
    if not hasattr(Cache, "get_max_length"):
        Cache.get_max_length = lambda self: None
    if not hasattr(Cache, "get_usable_length"):
        Cache.get_usable_length = lambda self, new_seq_length, layer_idx=0: self.get_seq_length(layer_idx)


_patch_legacy_cache_api()


def load_for_eval(model_name: str, adapter_path: Optional[str] = None, fast_moe: bool = False):
    """Return (model, tokenizer) ready for inference.

    If adapter_path is given and exists, the LoRA adapter is attached and its tokenizer
    is used (it was saved alongside the adapter at fine-tuning time).
    """
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    if getattr(config, "model_type", None) == "deepseek":
        patch_transformers_cache_for_deepseek()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=_quant_config(),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
        config=config,
    )
    # Must linearize BEFORE attaching the adapter so PEFT target paths (...gate.gate)
    # match the structure used at fine-tune time.
    n_gates = linearize_deepseek_moe_gates(model)
    if n_gates:
        print("Linearized {} DeepSeek MoEGate modules for LoRA/router hooks.".format(n_gates))
    if fast_moe:
        from fast_moe import patch_fast_moe  # noqa: PLC0415
        print("fast MoE: vectorized {} MoE blocks".format(patch_fast_moe(model)))

    model.config.use_cache = True

    tokenizer_src = model_name
    if adapter_path and os.path.isdir(adapter_path):
        model = PeftModel.from_pretrained(model, adapter_path)
        tokenizer_src = adapter_path

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return model, tokenizer
