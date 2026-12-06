"""Tests for the round-2 pretrained-centred baselines (loss.py: kl_anchor, l2_anchor,
distill, l2sp_router, frozen_router)."""
import os
import sys
import unittest
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from loss import (UsageWindow, anchor_usage_loss, compute_loss, router_distill_loss,  # noqa: E402
                  router_l2sp_penalty)


def _logits_with_usage(m, t=4000, seed=0):
    """Token logits whose mean softmax is close to m (log m plus small noise)."""
    g = torch.Generator().manual_seed(seed)
    return (m.log().unsqueeze(0) + 1e-3 * torch.randn(t, m.numel(), generator=g)).requires_grad_()


class AnchorUsageTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(1)
        self.m = torch.softmax(torch.randn(2, 16, generator=g), -1)

    def test_zero_at_prior(self):
        logits = [_logits_with_usage(self.m[l]) for l in range(2)]
        for kind in ("kl", "l2"):
            v = anchor_usage_loss(logits, self.m, kind)
            self.assertLess(abs(v.item()), 1e-5, kind)

    def test_positive_away_from_prior_and_matches_formula(self):
        logits = [torch.randn(300, 16, requires_grad=True) for _ in range(2)]
        pbar = [torch.softmax(x.detach(), -1).mean(0) for x in logits]
        kl = sum((p * (p.log() - self.m[l].log())).sum() for l, p in enumerate(pbar)) / 2
        l2 = sum(((p - self.m[l]) ** 2).sum() for l, p in enumerate(pbar)) / 2
        self.assertAlmostEqual(anchor_usage_loss(logits, self.m, "kl").item(), kl.item(), places=5)
        self.assertAlmostEqual(anchor_usage_loss(logits, self.m, "l2").item(), l2.item(), places=6)

    def test_gradient_matches_autograd_without_window(self):
        x = torch.randn(64, 16, dtype=torch.float32, requires_grad=True)
        anchor_usage_loss([x], self.m[:1], "kl").backward()
        g1 = x.grad.clone()
        y = x.detach().clone().requires_grad_()
        p = torch.softmax(y, -1).mean(0)
        (p * (p.log() - self.m[0].log())).sum().backward()
        self.assertTrue(torch.allclose(g1, y.grad, atol=1e-6))

    def test_window_value_uses_history_gradient_uses_current(self):
        win = UsageWindow(2)
        a = torch.randn(50, 16)
        anchor_usage_loss([a], self.m[:1], "l2", window=win)
        win.commit()
        b = torch.randn(50, 16, requires_grad=True)
        v = anchor_usage_loss([b], self.m[:1], "l2", window=win)
        pa, pb = torch.softmax(a, -1).sum(0), torch.softmax(b.detach(), -1).sum(0)
        expect = (((pa + pb) / 100 - self.m[0]) ** 2).sum()
        self.assertAlmostEqual(v.item(), expect.item(), places=6)


class ReverseKLTest(unittest.TestCase):
    def test_reverse_kl_formula_and_zero_at_prior(self):
        m = torch.softmax(torch.randn(1, 16, generator=torch.Generator().manual_seed(3)), -1)
        self.assertLess(abs(anchor_usage_loss([_logits_with_usage(m[0])], m, "klrev").item()), 1e-5)
        x = torch.randn(300, 16)
        p = torch.softmax(x, -1).mean(0)
        exp = (m[0] * (m[0].log() - p.log())).sum()
        self.assertAlmostEqual(anchor_usage_loss([x], m, "klrev").item(), exp.item(), places=5)


class DistillTest(unittest.TestCase):
    def test_zero_when_equal_positive_otherwise(self):
        x = torch.randn(2, 10, 8)
        self.assertLess(router_distill_loss([x.clone().requires_grad_()], [x]).item(), 1e-6)
        y = torch.randn(2, 10, 8, requires_grad=True)
        v = router_distill_loss([y], [x])
        self.assertGreater(v.item(), 0)
        v.backward()
        self.assertIsNotNone(y.grad)

    def test_mask_drops_padding(self):
        x, y = torch.randn(1, 4, 8), torch.randn(1, 4, 8, requires_grad=True)
        mask = torch.tensor([[1, 1, 0, 0]])
        full = router_distill_loss([y[:, :2]], [x[:, :2]])
        self.assertAlmostEqual(router_distill_loss([y], [x], mask).item(), full.item(), places=6)


class _LoraLin(torch.nn.Module):
    def __init__(self, i, o, r, s):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(i, r, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(r, o, bias=False)})
        self.scaling = {"default": s}


class _FakeLoraModel(torch.nn.Module):
    def __init__(self, n_layers=3):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for _ in range(n_layers):
            blk = torch.nn.Module()
            blk.mlp = torch.nn.Module()
            blk.mlp.gate = _LoraLin(6, 4, 2, 2.0)
            blk.mlp.gate_proj = _LoraLin(6, 4, 2, 2.0)  # must NOT be counted as a router
            self.layers.append(blk)


class L2SPTest(unittest.TestCase):
    def test_zero_at_init_and_formula(self):
        m = _FakeLoraModel()
        for blk in m.layers:
            torch.nn.init.zeros_(blk.mlp.gate.lora_B["default"].weight)
        self.assertEqual(router_l2sp_penalty(m, 3).item(), 0.0)
        for blk in m.layers:
            torch.nn.init.normal_(blk.mlp.gate.lora_B["default"].weight)
        exp = torch.stack([((2.0 * blk.mlp.gate.lora_B["default"].weight @ blk.mlp.gate.lora_A["default"].weight) ** 2).sum()
                           for blk in m.layers]).mean()
        self.assertAlmostEqual(router_l2sp_penalty(m, 3).item(), exp.item(), places=5)

    def test_layer_count_guard(self):
        with self.assertRaises(RuntimeError):
            router_l2sp_penalty(_FakeLoraModel(), 4)


class _FakeModel(torch.nn.Module):
    def __init__(self, router_logits):
        super().__init__()
        self.config = SimpleNamespace(model_type="fake", output_router_logits=True)
        self.router_logits = router_logits

    def forward(self, **_kwargs):
        return SimpleNamespace(loss=torch.tensor(2.0, requires_grad=True), router_logits=self.router_logits)


class ComputeLossTest(unittest.TestCase):
    def test_frozen_router_is_plain_ce(self):
        m = _FakeModel([torch.randn(5, 8, requires_grad=True)])
        r = compute_loss(m, {"input_ids": torch.zeros(1, 5)}, "frozen_router", {"top_k": 2}, 0)
        self.assertEqual(r["total"].item(), 2.0)
        self.assertIsNone(r["reg"])

    def test_kl_anchor_ramped_weight(self):
        m = _FakeModel([torch.randn(5, 8, requires_grad=True)])
        prior = torch.full((1, 8), 1 / 8)
        cfg = {"top_k": 2, "lambda_base": 1.0, "ramp_steps": 10, "num_moe_layers": 1}
        r = compute_loss(m, {"input_ids": torch.zeros(1, 5)}, "kl_anchor", cfg, 5, prior=prior)
        self.assertAlmostEqual(r["weight"], 0.5)
        self.assertAlmostEqual(r["total"].item(), 2.0 + 0.5 * r["reg"].item(), places=5)


if __name__ == "__main__":
    unittest.main()
