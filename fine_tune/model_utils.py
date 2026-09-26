"""Model + tokenizer loading utilities for fine-tuning (QLoRA 4-bit + LoRA).

Training normally uses one visible GPU. Set ``model_parallel=True`` with two visible
GPUs to balance whole decoder layers across them in a single training process.
"""
from __future__ import annotations

import os
import sys
from typing import Dict

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Repo root (parent of fine_tune/) so we can import moe_backbone_utils.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from moe_backbone_utils import (  # noqa: E402
    linearize_deepseek_moe_gates,
    lora_target_modules_for_model,
    patch_transformers_cache_for_deepseek,
    set_router_aux_loss,
)


def load_tokenizer(model_name: str, max_seq_length: int, padding_side: str = "right"):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, padding_side=padding_side
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        tokenizer.model_max_length = max_seq_length
    except Exception:
        pass
    return tokenizer


def _quant_config(compute_dtype=torch.bfloat16) -> BitsAndBytesConfig:
    # NF4 double-quant QLoRA: required for deepseekmoe-16B (and the 12B huihui) on a
    # single 24GB RTX 4090; also the default path for the smaller Qwen MoE.
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def load_base_model(
    model_name: str,
    enable_router_logits: bool = False,
    gradient_checkpointing: bool = True,
    for_training: bool = True,
    router_aux_loss_coef: float = 0.0,
    model_parallel: bool = False,
):
    """Load the base MoE model in 4-bit on one or two visible GPUs.

    router_aux_loss_coef controls the model's *inherent* MoE load-balancing loss:
      - 0.0 (default): disabled, so only our Di-Pen / CE objective drives training.
      - >0.0:          the built-in aux loss is added to the training loss. This is
                       only computed when router logits are exposed, so we force
                       output_router_logits on whenever the coef is active (even for
                       the 'ce' condition, which otherwise never exposes them).
                       DeepSeek uses config.aux_loss_alpha / MoEGate.alpha instead of
                       router_aux_loss_coef; both are wired via set_router_aux_loss.

    Sets `model._ieee_use_gradient_checkpointing` to the effective GC flag so
    `add_lora` does not re-enable checkpointing after DeepSeek proposed-loss runs
    force it off (hook-captured gate logits must remain in the autograd graph).
    """
    if model_parallel:
        if not torch.cuda.is_available():
            raise RuntimeError("--model_parallel requires CUDA.")
        if torch.cuda.device_count() < 2:
            raise RuntimeError(
                "--model_parallel requires two visible GPUs. Launch with "
                "CUDA_VISIBLE_DEVICES=0,1."
            )
        device_map = "balanced"
    else:
        device_map = {"": 0}

    want_router_logits = bool(enable_router_logits) or float(router_aux_loss_coef) > 0.0
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    if getattr(config, "model_type", None) == "deepseek":
        patch_transformers_cache_for_deepseek()
    if want_router_logits and hasattr(config, "output_router_logits"):
        config.output_router_logits = True

    # CRITICAL: aux-loss coef must be set on `config` BEFORE from_pretrained().
    # Qwen2MoeForCausalLM.__init__ does `self.router_aux_loss_coef = config.router_aux_loss_coef`
    # ONCE at construction time and reads that cached float in forward() (never the live
    # config object). DeepSeek likewise caches config.aux_loss_alpha onto MoEGate.alpha.
    set_router_aux_loss(config, model=None, coef=float(router_aux_loss_coef))

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=_quant_config(),
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map=device_map,
            config=config,
            attn_implementation="sdpa",
        )
    except (ValueError, TypeError) as e:
        # Some trust_remote_code architectures don't accept attn_implementation
        # (custom modeling code that doesn't route it through). Fall back to
        # whatever transformers picks by default rather than hard-failing.
        print("attn_implementation='sdpa' not accepted by this model ({}); "
              "falling back to default attention backend.".format(e))
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=_quant_config(),
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map=device_map,
            config=config,
        )

    # Keep live modules in sync (DeepSeek MoEGate.alpha; Qwen module attr).
    set_router_aux_loss(model.config, model=model, coef=float(router_aux_loss_coef))
    if want_router_logits and hasattr(model.config, "output_router_logits"):
        model.config.output_router_logits = True

    # DeepSeek MoEGate -> inner Linear so LoRA target "gate_linear" and router hooks work.
    n_gates = linearize_deepseek_moe_gates(model)
    if model_parallel:
        print("Model-parallel device map: {}".format(getattr(model, "hf_device_map", {})))
    use_gc = bool(gradient_checkpointing)
    if n_gates:
        print("Linearized {} DeepSeek MoEGate modules for LoRA/router hooks.".format(n_gates))
        # Hook-based Di-Pen is incompatible with activation checkpointing: the first
        # checkpoint pass detaches gate logits, silently zeroing the proposed gradient.
        if want_router_logits and use_gc:
            print(
                "Disabling gradient checkpointing for DeepSeek proposed/router training "
                "(hook-captured gate logits must stay in the autograd graph)."
            )
            use_gc = False

    model.config.use_cache = False
    model._ieee_use_gradient_checkpointing = use_gc

    if for_training:
        # use_reentrant=False is REQUIRED: reentrant checkpointing detaches the MoE
        # router_logits from the autograd graph, which silently zeroes the proposed
        # diversity-penalty gradient (making 'proposed' identical to 'ce').
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=use_gc,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    return model


def add_lora(model, lora_cfg: Dict, gradient_checkpointing: bool = True):
    target_modules = lora_target_modules_for_model(model, lora_cfg["target_modules"])
    lora_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        target_modules=target_modules,
        lora_dropout=float(lora_cfg["dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    # Honour DeepSeek proposed-loss GC override stamped by load_base_model.
    use_gc = getattr(model, "_ieee_use_gradient_checkpointing", gradient_checkpointing)
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    if use_gc and hasattr(model, "gradient_checkpointing_enable"):
        # Non-reentrant checkpointing keeps router_logits in the graph (see load_base_model).
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model
