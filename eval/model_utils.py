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
    DynamicCache,
)
from peft import PeftModel

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from moe_backbone_utils import linearize_deepseek_moe_gates  # noqa: E402


def _quant_config(compute_dtype=torch.bfloat16) -> BitsAndBytesConfig:
    # Same NF4 QLoRA path as fine_tune: needed so deepseekmoe-16B fits a 24GB 4090.
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def _patch_deepseek_cache_compat() -> None:
    """Restore the cache API expected by DeepSeek's Transformers 4.36 code."""
    probe = DynamicCache()

    if not hasattr(probe, "seen_tokens"):
        # In an unlimited DynamicCache, the retained sequence length is also the
        # number of tokens seen by DeepSeek's generation preparation code.
        setattr(
            DynamicCache,
            "seen_tokens",
            property(lambda cache: cache.get_seq_length()),
        )

    if not hasattr(probe, "get_max_length"):
        # The old API represented an unlimited dynamic cache with None.
        setattr(DynamicCache, "get_max_length", lambda cache: None)

    if not hasattr(probe, "get_usable_length"):
        # With no eviction limit, all previously cached tokens remain usable.
        def get_usable_length(cache, new_seq_length, layer_idx=0):
            del new_seq_length
            return cache.get_seq_length(layer_idx)

        setattr(DynamicCache, "get_usable_length", get_usable_length)


def load_for_eval(model_name: str, adapter_path: Optional[str] = None):
    """Return (model, tokenizer) ready for inference.

    If adapter_path is given and exists, the LoRA adapter is attached and its tokenizer
    is used (it was saved alongside the adapter at fine-tuning time).
    """
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    if getattr(config, "model_type", None) == "deepseek":
        _patch_deepseek_cache_compat()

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
