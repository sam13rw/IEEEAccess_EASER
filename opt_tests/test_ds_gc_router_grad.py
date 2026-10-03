"""Check that router-loss gradients through hook-captured DeepSeek gate logits are the same
with non-reentrant gradient checkpointing on and off.

Usage: CUDA_VISIBLE_DEVICES=0 python opt_tests/test_ds_gc_router_grad.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fine_tune"))
sys.path.insert(0, os.path.join(HERE, ".."))

from loss import forward_with_router  # noqa: E402
from model_utils import add_lora, load_base_model, load_tokenizer  # noqa: E402

NAME = "deepseek-ai/deepseek-moe-16b-base"
LORA = {"r": 8, "alpha": 16, "dropout": 0.0, "exclude_routed_experts": True,
        "target_modules": ["q_proj", "v_proj", "gate"]}


def router_grads(model, batch):
    model.zero_grad(set_to_none=True)
    out, rl = forward_with_router(model, batch, True)
    probs = [torch.softmax(x.float(), dim=-1) for x in rl]
    reg = sum((p.mean(0) ** 2).sum() for p in probs)  # router-only objective
    (reg + 0.0 * out.loss).backward()
    g = {n: p.grad.detach().float().clone() for n, p in model.named_parameters()
         if p.requires_grad and p.grad is not None and "gate" in n and "proj" not in n}
    return len(rl), g, torch.cuda.max_memory_allocated() / 2**30


def main():
    tok = load_tokenizer(NAME, 128)
    model = load_base_model(NAME, enable_router_logits=True, gradient_checkpointing=False,
                            for_training=True, upcast_fp32=False, fast_moe=True)
    model._ieee_use_gradient_checkpointing = True
    print("static GiB after load: {:.2f}".format(torch.cuda.memory_allocated() / 2**30))
    model = add_lora(model, LORA, gradient_checkpointing=True)
    model.train()
    enc = tok(["The capital of France is Paris, and the river is the Seine.",
               "Two plus two equals four; three times three equals nine."],
              return_tensors="pt", padding=True).to("cuda")
    batch = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": enc["input_ids"]}
    torch.manual_seed(0)
    n_gc, g_gc, m_gc = router_grads(model, batch)
    model.gradient_checkpointing_disable()
    torch.manual_seed(0)
    n_no, g_no, m_no = router_grads(model, batch)
    print("layers captured: gc={} no_gc={}; peak GiB gc={:.1f} no_gc={:.1f}".format(n_gc, n_no, m_gc, m_no))
    assert n_gc == n_no > 0, "capture count differs"
    assert set(g_gc) == set(g_no) and len(g_gc) > 0, "missing router grads"
    worst, zero_gc, zero_no, cos_min = 0.0, 0, 0, 1.0
    for k in g_gc:
        a, b = g_gc[k], g_no[k]
        za, zb = bool(a.abs().max() == 0), bool(b.abs().max() == 0)
        zero_gc += za
        zero_no += zb
        if not zb:
            worst = max(worst, float((a - b).norm() / (b.norm() + 1e-12)))
            cos_min = min(cos_min, float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)))
    print("router LoRA params: {}, all-zero gc={} no_gc={}, worst rel diff {:.2e}, min cosine {:.5f}".format(
        len(g_gc), zero_gc, zero_no, worst, cos_min))
    assert zero_gc == zero_no and cos_min > 0.999
    print("GC ROUTER GRAD PASS")


if __name__ == "__main__":
    main()
