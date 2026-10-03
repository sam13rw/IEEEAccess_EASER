import os
import sys
import unittest
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from loss import (
    UsageWindow,
    compute_loss,
    dipen_batch_loss,
    dipen_token_loss,
    dirichlet_kl,
    switch_load_balancing_loss,
)


def _cyclic_balanced_logits(num_experts, top_k):
    logits = torch.zeros(num_experts, num_experts)
    for token in range(num_experts):
        for offset in range(top_k):
            logits[token, (token + offset) % num_experts] = 1e-3
    return logits.requires_grad_()


class _FakeSwitchModel(torch.nn.Module):
    def __init__(self, router_logits):
        super().__init__()
        self.config = SimpleNamespace(model_type="fake", output_router_logits=True)
        self.router_logits = router_logits

    def forward(self, **_kwargs):
        return SimpleNamespace(
            loss=torch.tensor(1.0, requires_grad=True),
            router_logits=self.router_logits,
        )


class SwitchLoadBalancingLossTest(unittest.TestCase):
    def test_uniform_probabilities_and_balanced_assignments_are_one(self):
        logits = _cyclic_balanced_logits(num_experts=8, top_k=2)
        loss = switch_load_balancing_loss(logits, top_k=2)
        self.assertAlmostEqual(loss.item(), 1.0, places=6)

    def test_top_k_frequencies_are_normalized_by_token_count_times_k(self):
        for num_experts, top_k in ((8, 4), (12, 6)):
            with self.subTest(num_experts=num_experts, top_k=top_k):
                logits = _cyclic_balanced_logits(num_experts, top_k)
                loss = switch_load_balancing_loss(logits, top_k=top_k)
                # Balanced f_i and P_i both sum to one, so N*dot(f,P)=1.
                # Omitting K from f_i's denominator would produce approximately K.
                self.assertAlmostEqual(loss.item(), 1.0, places=6)

    def test_fully_concentrated_top1_routing_approaches_num_experts(self):
        num_experts = 8
        logits = torch.full((16, num_experts), -8.0)
        logits[:, 0] = 8.0
        logits.requires_grad_()
        loss = switch_load_balancing_loss(logits, top_k=1)
        self.assertGreater(loss.item(), 7.9)
        self.assertAlmostEqual(loss.item(), float(num_experts), places=4)

    def test_padding_logits_do_not_affect_loss(self):
        logits = torch.randn(2, 4, 6, requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
        changed = logits.detach().clone()
        changed[~mask.bool()] = torch.randn_like(changed[~mask.bool()]) * 1000
        changed.requires_grad_()
        original_loss = switch_load_balancing_loss(logits, 2, mask)
        changed_loss = switch_load_balancing_loss(changed, 2, mask)
        self.assertAlmostEqual(changed_loss.item(), original_loss.item(), places=7)

    def test_backward_has_finite_nonzero_router_gradients(self):
        logits = torch.randn(10, 7, requires_grad=True)
        loss = switch_load_balancing_loss(logits, top_k=3)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(torch.count_nonzero(logits.grad).item(), 0)

    def test_layer_losses_are_averaged_not_summed(self):
        logits = torch.randn(10, 7, requires_grad=True)
        one_layer = switch_load_balancing_loss(logits, top_k=3)
        duplicated = switch_load_balancing_loss([logits, logits], top_k=3)
        self.assertAlmostEqual(duplicated.item(), one_layer.item(), places=7)

    def test_invalid_top_k_raises(self):
        logits = torch.randn(3, 4, requires_grad=True)
        for top_k in (0, -1, 5):
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(ValueError, r"1 <= K <= N"):
                    switch_load_balancing_loss(logits, top_k=top_k)

    def test_missing_and_detached_router_logits_fail_clearly(self):
        with self.assertRaisesRegex(RuntimeError, "no router logits"):
            switch_load_balancing_loss([], top_k=1)
        with self.assertRaisesRegex(RuntimeError, "detached"):
            switch_load_balancing_loss(torch.randn(3, 4), top_k=1)

    def test_switch_training_does_not_silently_fall_back_to_ce(self):
        cases = [
            (None, "no router logits|none were captured"),
            ([torch.randn(3, 4)], "detached"),
        ]
        for router_logits, message in cases:
            with self.subTest(message=message):
                model = _FakeSwitchModel(router_logits)
                batch = {"input_ids": torch.ones(1, 3, dtype=torch.long)}
                with self.assertRaisesRegex(RuntimeError, message):
                    compute_loss(
                        model,
                        batch,
                        mode="switch",
                        loss_cfg={
                            "top_k": 1,
                            "num_experts": 4,
                            "num_moe_layers": 1,
                            "lambda_switch": 0.001,
                        },
                        global_step=0,
                    )


class DirichletKLTest(unittest.TestCase):
    def test_matches_torch_distributions_kl(self):
        torch.manual_seed(0)
        for n, alpha in ((4, 3.0), (60, 70.0), (64, 70.0)):
            p = torch.softmax(torch.randn(n), -1)
            q = torch.softmax(torch.randn(n), -1)
            ref = torch.distributions.kl_divergence(
                torch.distributions.Dirichlet(alpha * p), torch.distributions.Dirichlet(alpha * q)
            )
            self.assertAlmostEqual(dirichlet_kl(p, q, alpha).item(), ref.item(), delta=1e-3 * max(1.0, abs(ref.item())))

    def test_zero_at_prior_mean_positive_elsewhere(self):
        torch.manual_seed(1)
        m = torch.softmax(torch.randn(60), -1)
        self.assertAlmostEqual(dirichlet_kl(m, m, 70.0).item(), 0.0, places=3)
        for _ in range(5):
            p = torch.softmax(torch.randn(60), -1)
            self.assertGreater(dirichlet_kl(p, m, 70.0).item(), 0.0)

    def test_prior_mean_is_stationary_on_simplex(self):
        m = torch.softmax(torch.randn(60), -1)
        z = m.log().clone().requires_grad_()
        dirichlet_kl(torch.softmax(z, -1), m, 70.0).backward()
        self.assertLess(z.grad.abs().max().item(), 1e-3)


class UsageWindowTest(unittest.TestCase):
    def test_value_is_window_mean_gradient_is_current_microbatch(self):
        torch.manual_seed(2)
        win = UsageWindow(3)
        olds = [torch.softmax(torch.randn(5, 6), -1) for _ in range(2)]
        for o in olds:
            win.estimate(0, o)
            win.commit()
        logits = torch.randn(4, 6, requires_grad=True)
        p = torch.softmax(logits, -1)
        pbar, _, t = win.estimate(0, p)
        want = (sum(o.sum(0) for o in olds) + p.detach().sum(0)) / 14.0
        self.assertEqual(t, 14)
        self.assertTrue(torch.allclose(pbar.detach(), want, atol=1e-6))
        g1 = torch.autograd.grad((pbar * torch.arange(6.0)).sum(), logits)[0]
        logits2 = logits.detach().clone().requires_grad_()
        g2 = torch.autograd.grad((torch.softmax(logits2, -1).mean(0) * torch.arange(6.0)).sum(), logits2)[0]
        self.assertTrue(torch.allclose(g1, g2, atol=1e-6))

    def test_window_one_equals_plain_switch(self):
        logits = torch.randn(10, 7, requires_grad=True)
        a = switch_load_balancing_loss(logits, 3)
        b = switch_load_balancing_loss(logits, 3, window=UsageWindow(1))
        self.assertAlmostEqual(a.item(), b.item(), places=6)


class DiPenTest(unittest.TestCase):
    def test_uniform_batch_zero_at_balance_and_padding_invariant(self):
        logits = torch.zeros(12, 8, requires_grad=True)
        self.assertAlmostEqual(dipen_batch_loss(logits, 70.0).item(), 0.0, places=4)
        x = torch.randn(2, 4, 6, requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
        y = x.detach().clone()
        y[~mask.bool()] = 1000 * torch.randn_like(y[~mask.bool()])
        self.assertAlmostEqual(
            dipen_batch_loss(x, 70.0, mask).item(), dipen_batch_loss(y, 70.0, mask).item(), places=5
        )

    def test_anchor_zero_at_prior(self):
        logits = torch.randn(50, 8)
        prior = torch.softmax(logits, -1).mean(0, keepdim=True)
        self.assertAlmostEqual(dipen_batch_loss(logits, 70.0, prior=prior).item(), 0.0, places=3)

    def test_imbalance_increases_uniform_penalty_and_gradient_restores(self):
        logits = torch.zeros(32, 8)
        logits[:, 0] = 2.0
        logits.requires_grad_()
        val = dipen_batch_loss(logits, 70.0)
        self.assertGreater(val.item(), 0.1)
        val.backward()
        # descent lowers the over-used expert's logit
        self.assertGreater(logits.grad[:, 0].mean().item(), 0.0)

    def test_token_anchor_zero_when_equal(self):
        logits = torch.randn(9, 8, requires_grad=True)
        self.assertAlmostEqual(dipen_token_loss(logits, logits.detach(), 70.0).item(), 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
