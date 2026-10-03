"""GPU equivalence + speed test: HF expert loop vs fast_moe (frozen NF4 routed experts).

Usage: CUDA_VISIBLE_DEVICES=0 python opt_tests/test_fast_moe.py --backbone qwen
"""
import os
import sys
import time

import fire
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "fine_tune"))
import fast_moe  # noqa: E402
from model_utils import load_base_model, load_tokenizer  # noqa: E402

NAMES = {"qwen": "Qwen/Qwen1.5-MoE-A2.7B-Chat", "deepseekmoe": "deepseek-ai/deepseek-moe-16b-base"}
BLOCK = {"qwen": "Qwen2MoeSparseMoeBlock", "deepseekmoe": "DeepseekMoE"}


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def main(backbone="qwen", layers=(1, 5, 12, 20), batch=8, seqlen=80):
    name = NAMES[backbone]
    tok = load_tokenizer(name, 512)
    model = load_base_model(name, enable_router_logits=False, gradient_checkpointing=False,
                            for_training=True, upcast_fp32=False)
    model.train()  # DeepSeek uses its training path in train mode
    blocks = [m for m in model.modules() if m.__class__.__name__ == BLOCK[backbone]]
    print("moe blocks:", len(blocks))

    # realistic inputs: capture hidden states entering each tested block on ARC-like text
    text = ["Question: Which gas do plants absorb from the air to make food?\nA. oxygen\nB. carbon dioxide\n"
            "C. nitrogen\nD. helium\nAnswer: B. carbon dioxide " * 3] * batch
    enc = tok(text, return_tensors="pt", truncation=True, max_length=seqlen).to("cuda")
    captured = {}
    hooks = [blocks[i].register_forward_pre_hook(lambda m, a, i=i: captured.__setitem__(i, a[0].detach().clone()))
             for i in layers]
    with torch.no_grad():
        model(**enc)
    for h in hooks:
        h.remove()

    torch.manual_seed(0)
    ok = True
    for i in layers:
        blk = blocks[i]
        x0 = captured[i].clone().requires_grad_()
        out0 = blk(x0)
        y0 = out0[0] if isinstance(out0, tuple) else out0
        r = torch.randn_like(y0)
        (y0.float() * r.float()).sum().backward()
        g0 = x0.grad.clone()

        stacked = fast_moe.StackedExperts(list(blk.experts))
        blk._stacked = stacked
        fwd = fast_moe._qwen_forward if backbone == "qwen" else fast_moe._deepseek_forward
        x1 = captured[i].clone().requires_grad_()
        out1 = fwd(blk, x1)
        y1 = out1[0] if isinstance(out1, tuple) else out1
        (y1.float() * r.float()).sum().backward()
        g1 = x1.grad.clone()
        ey, eg = rel(y1, y0), rel(g1, g0)
        extra = ""
        if isinstance(out0, tuple):
            extra = " router_logits rel err {:.2e}".format(rel(out1[1], out0[1]))
        print("layer {:2d}: output rel err {:.2e}  input-grad rel err {:.2e}{}".format(i, ey, eg, extra))
        ok &= ey < 2e-2 and eg < 3e-2
        del blk._stacked

    # full-model speed: forward+backward on a training-like batch, loop vs fast
    def step():
        out = model(**enc, labels=enc["input_ids"])
        out.loss.backward()
        model.zero_grad(set_to_none=True)

    for p in model.parameters():
        p.requires_grad_(False)
    model.get_input_embeddings().weight.requires_grad_(True)  # make the graph reach every layer
    for _ in range(2):
        step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    t_loop = (time.time() - t0) / 5
    torch.cuda.reset_peak_memory_stats()
    n = fast_moe.patch_fast_moe(model)
    for _ in range(2):
        step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    t_fast = (time.time() - t0) / 5
    print("patched {} blocks; fwd+bwd per step: loop {:.2f}s  fast {:.2f}s  speedup {:.2f}x  peak mem fast {:.1f} GB".format(
        n, t_loop, t_fast, t_loop / t_fast, torch.cuda.max_memory_allocated() / 1e9))
    print("EQUIVALENCE", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    fire.Fire(main)
