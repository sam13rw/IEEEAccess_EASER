"""Vectorized routed-expert computation for frozen NF4 experts (Qwen2-MoE, DeepSeekMoE).

The Hugging Face MoE blocks loop over experts in Python and index with GPU tensors,
which forces ~2 host-device synchronisations and ~6 small kernels per expert per layer
(Qwen: 60 experts x 24 layers). With the routed experts frozen (no LoRA on them), the
experts of one layer can be computed together:

  1. sort the T*K (token, expert) assignments by expert (one sync per layer for the
     largest group size),
  2. dequantize the stacked NF4 weights of all experts with ONE call per projection,
  3. run gate/up/down as batched matmuls over a padded [E, C_max, H] tensor,
  4. scatter-add the weighted expert outputs back to the tokens.

Backward is a custom autograd Function that re-dequantizes the weights instead of saving
them (the dequantized weights are ~1 GB per layer). Gradients flow to the hidden states
and to the routing weights (hence to the router); the frozen expert weights get none.

The math is identical to the loop (same bf16 dequantized weights, same activation); only
the accumulation order of the matmuls differs.
"""
from __future__ import annotations

import gc
import types

import torch
import torch.nn.functional as F

try:
    import bitsandbytes.functional as bnbF
    from bitsandbytes.functional import QuantState
except Exception:  # noqa: BLE001
    bnbF = None
    QuantState = None


# --------------------------------------------------------------------------- stacking
def _fp32_absmax(qs):
    if getattr(qs, "nested", False):
        absmax = bnbF.dequantize_blockwise(qs.absmax, qs.state2)
        absmax = absmax + qs.offset
        return absmax.float()
    return qs.absmax.float()


class StackedNF4:
    """All experts' weights of one projection as a single NF4 blob, shape [E, out, in]."""

    def __init__(self, linears):
        qs0 = linears[0].weight.quant_state
        self.E = len(linears)
        self.out_f, self.in_f = qs0.shape
        self.dtype = qs0.dtype
        self.blocksize = qs0.blocksize
        n = self.out_f * self.in_f
        if n % self.blocksize:
            raise ValueError("expert weight size not divisible by quant blocksize")
        packed, absmax = [], []
        for lin in linears:
            qs = lin.weight.quant_state
            if tuple(qs.shape) != (self.out_f, self.in_f) or qs.quant_type != "nf4" or qs.blocksize != self.blocksize:
                raise ValueError("experts must share shape / nf4 / blocksize")
            packed.append(lin.weight.data.reshape(-1))
            absmax.append(_fp32_absmax(qs))
        self.packed = torch.cat(packed).reshape(-1, 1)
        self.absmax = torch.cat(absmax)
        self.qs = QuantState(
            absmax=self.absmax, shape=torch.Size([self.E * self.out_f, self.in_f]), code=qs0.code,
            blocksize=self.blocksize, quant_type="nf4", dtype=self.dtype,
        )

    def dequant(self, idx=None) -> torch.Tensor:
        """Dequantize all experts, or only those in `idx` (1-D LongTensor on device)."""
        if idx is None:
            w = bnbF.dequantize_4bit(self.packed, self.qs)
            return w.view(self.E, self.out_f, self.in_f)
        n = idx.numel()
        packed = self.packed.view(self.E, -1).index_select(0, idx).reshape(-1, 1)
        absmax = self.absmax.view(self.E, -1).index_select(0, idx).reshape(-1)
        qs = QuantState(absmax=absmax, shape=torch.Size([n * self.out_f, self.in_f]), code=self.qs.code,
                        blocksize=self.blocksize, quant_type="nf4", dtype=self.dtype)
        return bnbF.dequantize_4bit(packed, qs).view(n, self.out_f, self.in_f)


class StackedExperts:
    def __init__(self, experts):
        self.gate = StackedNF4([e.gate_proj for e in experts])
        self.up = StackedNF4([e.up_proj for e in experts])
        self.down = StackedNF4([e.down_proj for e in experts])
        self.E = len(experts)


# --------------------------------------------------------------------------- kernel
class _ExpertsBMM(torch.autograd.Function):
    """Blocked SwiGLU experts over [n_blocks, rows, H]. Blocks are processed CHUNK_BLOCKS
    at a time, so at most CHUNK_BLOCKS dequantized weight copies are alive at once (long
    batches reach several hundred blocks per layer)."""

    @staticmethod
    def forward(ctx, xp, stacked, idx):
        n = xp.shape[0]
        g = xp.new_empty((n, xp.shape[1], stacked.gate.out_f))
        u = torch.empty_like(g)
        y = xp.new_empty((n, xp.shape[1], stacked.down.out_f))
        for s in range(0, n, CHUNK_BLOCKS):
            sl = slice(s, s + CHUNK_BLOCKS)
            i = idx[sl]
            w = stacked.gate.dequant(i)
            g[sl] = torch.bmm(xp[sl], w.transpose(1, 2))
            w = stacked.up.dequant(i)
            u[sl] = torch.bmm(xp[sl], w.transpose(1, 2))
            w = stacked.down.dequant(i)
            y[sl] = torch.bmm(F.silu(g[sl]) * u[sl], w.transpose(1, 2))
            del w
        ctx.stacked = stacked
        ctx.idx = idx
        ctx.save_for_backward(g, u)
        return y

    @staticmethod
    def backward(ctx, dy):
        g_all, u_all = ctx.saved_tensors
        st, idx = ctx.stacked, ctx.idx
        dx = dy.new_empty((dy.shape[0], dy.shape[1], st.gate.in_f))
        for s in range(0, dy.shape[0], CHUNK_BLOCKS):
            sl = slice(s, s + CHUNK_BLOCKS)
            i = idx[sl]
            g, u = g_all[sl].float(), u_all[sl].float()
            w = st.down.dequant(i)
            da = torch.bmm(dy[sl], w).float()
            sg = torch.sigmoid(g)
            dg = (da * u * sg * (1.0 + g * (1.0 - sg))).to(dy.dtype)
            du = (da * g * sg).to(dy.dtype)
            del da, sg, g, u
            w = st.gate.dequant(i)
            d = torch.bmm(dg, w)
            w = st.up.dequant(i)
            d += torch.bmm(du, w)
            dx[sl] = d
            del w, d, dg, du
        return dx, None, None


CHUNK_BLOCKS = 32
BLOCK_ROWS = 64


def grouped_experts(x: torch.Tensor, sel: torch.Tensor, weights: torch.Tensor, stacked: StackedExperts) -> torch.Tensor:
    """x [T,H]; sel [T,K] expert ids; weights [T,K] routing weights -> [T,H].

    Assignments are sorted by expert and cut into blocks of at most BLOCK_ROWS rows, so
    padding is bounded by BLOCK_ROWS-1 rows per hit expert (skewed routing would
    otherwise pad every expert to the busiest expert's count). Each block dequantizes
    its own expert's weights, so no weight copy is gathered.
    """
    t, k = sel.shape
    e = stacked.E
    flat_e = sel.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_sorted = flat_e[order]
    tok_sorted = order // k
    counts = torch.bincount(flat_e, minlength=e)
    counts_cpu = counts.cpu()  # the single host sync of the layer
    rows = max(1, min(BLOCK_ROWS, int(counts_cpu.max())))
    nb_cpu = (counts_cpu + rows - 1) // rows
    block_expert = torch.repeat_interleave(torch.arange(e), nb_cpu).to(x.device, non_blocking=True)
    block_start = (torch.cumsum(nb_cpu, 0) - nb_cpu).to(x.device, non_blocking=True)
    n_blocks = int(nb_cpu.sum())
    starts = torch.cumsum(counts, 0) - counts
    pos = torch.arange(t * k, device=x.device) - starts[e_sorted]
    blk = block_start[e_sorted] + torch.div(pos, rows, rounding_mode="floor")
    row = pos % rows
    xp = x.new_zeros((n_blocks, rows, x.shape[-1]))
    xp = xp.index_put((blk, row), x[tok_sorted])
    yp = _ExpertsBMM.apply(xp, stacked, block_expert)
    y_assign = yp[blk, row] * weights.reshape(-1)[order].unsqueeze(-1).to(yp.dtype)
    out = torch.zeros_like(x)
    return out.index_add(0, tok_sorted, y_assign.to(x.dtype))


# --------------------------------------------------------------------------- patching
def _qwen_forward(self, hidden_states):
    b, s, h = hidden_states.shape
    x = hidden_states.view(-1, h)
    router_logits = self.gate(x)
    rw = F.softmax(router_logits, dim=1, dtype=torch.float)
    rw, sel = torch.topk(rw, self.top_k, dim=-1)
    if self.norm_topk_prob:
        rw = rw / rw.sum(dim=-1, keepdim=True)
    rw = rw.to(x.dtype)
    y = grouped_experts(x, sel, rw, self._stacked)
    shared = self.shared_expert(x)
    y = y + torch.sigmoid(self.shared_expert_gate(x)) * shared
    return y.reshape(b, s, h), router_logits


def _deepseek_forward(self, hidden_states):
    identity = hidden_states
    orig_shape = hidden_states.shape
    topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
    x = hidden_states.view(-1, hidden_states.shape[-1])
    y = grouped_experts(x, topk_idx, topk_weight, self._stacked).view(*orig_shape)
    if self.training and aux_loss is not None:
        from moe_backbone_utils import _resolve_add_auxiliary_loss  # noqa: PLC0415
        add = _resolve_add_auxiliary_loss(self.gate)
        if add is not None:
            y = add.apply(y, aux_loss)
    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def patch_fast_moe(model) -> int:
    """Stack the frozen NF4 routed experts of every MoE block and swap in the vectorized
    forward. The per-expert modules are deleted to free their (now duplicated) storage.
    Must run BEFORE LoRA is attached, and only when routed experts get no LoRA."""
    if bnbF is None:
        raise RuntimeError("bitsandbytes is required for fast MoE")
    n = 0
    for module in model.modules():
        cls = module.__class__.__name__
        if cls not in ("Qwen2MoeSparseMoeBlock", "DeepseekMoE") or hasattr(module, "_stacked"):
            continue
        experts = list(module.experts)
        if not all(hasattr(ex.gate_proj.weight, "quant_state") for ex in experts):
            raise RuntimeError("fast MoE needs NF4-quantized routed experts")
        module._stacked = StackedExperts(experts)
        module.experts = torch.nn.ModuleList()  # drop per-expert storage
        del experts
        gc.collect()  # free this layer's originals now, so the load peak stays ~one layer above steady state
        module.forward = types.MethodType(_qwen_forward if cls == "Qwen2MoeSparseMoeBlock" else _deepseek_forward, module)
        n += 1
    # The dropped expert modules sit in reference cycles; without an explicit collection
    # their ~7 GB of NF4 storage stays allocated for the whole run.
    gc.collect()
    torch.cuda.empty_cache()
    return n
