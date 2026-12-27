"""NextGAN2 field payoff and the paper simultaneous-gradient oracle."""

import unittest
from unittest.mock import patch

import torch
from methods._gan_base import _freeze_parameters
from methods.nextgan2 import NextGAN2
from torch import nn
from torch.nn import functional as F

from tests.helpers import _Critic, _fresh_real, _Generator, _RecordingSGD


class AffineField(nn.Module):
    output_mode = "field"

    def __init__(self):
        super().__init__()
        self.matrix = nn.Parameter(
            torch.tensor([[0.7, 0.3], [-0.2, 0.5]], dtype=torch.float64)
        )
        self.bias = nn.Parameter(torch.tensor([0.2, -0.1], dtype=torch.float64))

    def forward(self, labels, x, t):
        return x @ self.matrix.T + self.bias


def alpha(*shape, device=None, dtype=None, **kw):
    return torch.full(shape, 0.25, device=device, dtype=dtype)


class VectorPairTest(unittest.TestCase):
    def build(self):
        d = _Critic()
        d.critic = AffineField()
        return NextGAN2(
            _Generator(),
            [d],
            gen_lr=0.02,
            critic_lr=0.05,
            ema_decay=0.9,
            t_sampling=[1.0],
            noise_scale=0.0,
            critic_steps=2,
        )

    def test_full_payoff_matches_analytic_generator_gradient(self):
        models = [self.build()]
        real = torch.tensor([[[1.2, -0.8]], [[-0.6, 1.4]]], dtype=torch.float64)
        for model in models:
            fake = model.generator.backbone(torch.zeros_like(real))
            labels = torch.zeros(2, dtype=torch.long)
            time = torch.ones(2)
            with patch("torch.rand", side_effect=alpha):
                critic_loss, _, context = model._critic_loss(
                    [(real, fake)], labels, time
                )
                critic_loss.backward()
                self.assertIsNone(model.generator.backbone.bias.grad)
                with _freeze_parameters(model.matchers):
                    model._generator_loss(
                        [(real, fake)], labels, time, context
                    ).backward()
            field = model.matchers[0].critic
            v = field(None, 0.75 * fake.detach() + 0.25 * real, None).detach()
            expected = -v
            expected += 0.75 * ((real - fake.detach() - v) @ field.matrix.detach())
            self.assertTrue(
                torch.allclose(
                    model.generator.backbone.bias.grad,
                    expected.mean((0, 1)),
                    atol=1e-12,
                )
            )

    def test_full_cycle_updates_generator_with_finite_losses(self):
        model = self.build()
        real_batches = iter(
            (
                torch.tensor([[[1.2, -0.8]], [[-0.6, 1.4]]], dtype=torch.float64),
                torch.tensor([[[-0.3, 0.9]], [[1.7, -0.2]]], dtype=torch.float64),
            )
        )
        before = model.generator.backbone.bias.detach().clone()
        with patch("torch.rand", side_effect=alpha):
            logs = model.step(
                lambda: (next(real_batches), torch.zeros(2, dtype=torch.long))
            )
        self.assertFalse(torch.equal(model.generator.backbone.bias, before))
        self.assertTrue(all(torch.isfinite(v) for v in logs.values()))


class _AffineField(nn.Module):
    output_mode = "field"

    def __init__(self, spectral_norm=False):
        super().__init__()
        initial_weight = torch.tensor([[0.8, -0.4], [0.3, -0.6]], dtype=torch.float64)
        self.spectral_norm = spectral_norm
        if spectral_norm:
            self.linear = nn.utils.spectral_norm(
                nn.Linear(2, 2, bias=False, dtype=torch.float64)
            )
            with torch.no_grad():
                self.linear.weight_orig.copy_(initial_weight)
                self.linear.weight_u.copy_(
                    torch.tensor([0.6, 0.8], dtype=torch.float64)
                )
                self.linear.weight_v.copy_(
                    torch.tensor([-0.8, 0.6], dtype=torch.float64)
                )
        else:
            self.matrix = nn.Parameter(initial_weight)
        self.register_buffer("offset", torch.tensor([0.2, -0.1], dtype=torch.float64))
        self.calls = []

    @property
    def weight(self):
        return self.linear.weight_orig if self.spectral_norm else self.matrix

    def forward(self, labels, tokens, time):
        if self.spectral_norm:
            field = self.linear(tokens) + self.offset
            effective_weight = self.linear.weight
        else:
            effective_weight = self.matrix
            field = F.linear(tokens, effective_weight, self.offset)
        self.calls.append(
            (
                tokens.detach().clone(),
                self.weight.detach().clone(),
                effective_weight.detach().clone(),
                field.detach().clone(),
            )
        )
        return field


class PaperStepTest(unittest.TestCase):
    def _check_step(self, spectral_norm):
        generator = _Generator()
        critic = _Critic()
        critic.critic = _AffineField(spectral_norm)
        model = NextGAN2(
            generator,
            [critic],
            gen_lr=0.02,
            critic_lr=0.05,
            ema_decay=0.9,
            t_sampling=[1.0],
            noise_scale=0,
            grad_accum_steps=1,
            critic_steps=1,
        )
        field = critic.critic
        old_weight = field.weight.detach().clone()
        old_bias = generator.backbone.bias.detach().clone()
        real = torch.tensor([[[1.2, -0.8]], [[-0.5, 1.4]]], dtype=torch.float64)
        labels = torch.tensor([0, 1])
        alpha = torch.tensor([0.17, 0.83], dtype=torch.float64).view(2, 1, 1)

        # Independently perform one power iteration, then treat u/v as fixed
        # buffers when differentiating the normalized weight, as in torch SN.
        reference_weight = old_weight.clone().requires_grad_(True)
        if spectral_norm:
            reference_v = F.normalize(old_weight.T @ field.linear.weight_u, dim=0)
            reference_u = F.normalize(old_weight @ reference_v, dim=0)
            reference_effective = reference_weight / (
                reference_u @ reference_weight @ reference_v
            )
            fixed_effective = old_weight / (reference_u @ old_weight @ reference_v)
        else:
            reference_effective = reference_weight
            fixed_effective = old_weight

        # Paper gradients use one shared sample and the same pre-update
        # effective critic. Each loss owns only its optimizer gradient.
        fixed_fake = old_bias.view(1, 1, -1).expand_as(real)
        fixed_query = alpha * real + (1 - alpha) * fixed_fake
        d_field = F.linear(fixed_query, reference_effective, field.offset)
        d_loss = 0.5 * (d_field - (real - fixed_fake)).square().flatten(1).sum(1).mean()
        expected_d_gradient = torch.autograd.grad(d_loss, reference_weight)[0]

        reference_bias = old_bias.clone().requires_grad_(True)
        live_fake = reference_bias.view(1, 1, -1).expand_as(real)
        query = alpha * real + (1 - alpha) * live_fake
        displacement = real - live_fake
        g_field = F.linear(query, fixed_effective, field.offset)
        g_loss = (
            (g_field * displacement - 0.5 * g_field.square()).flatten(1).sum(1).mean()
        )
        expected_g_gradient = torch.autograd.grad(g_loss, reference_bias)[0]
        detached_field_gradient = -g_field.detach().sum(1).mean(0)
        self.assertFalse(torch.allclose(expected_g_gradient, detached_field_gradient))

        events = []
        d_optimizer = _RecordingSGD(field.weight, 0.05, events, "D")
        g_optimizer = _RecordingSGD(generator.backbone.bias, 0.02, events, "G")
        model.critic_optimizer = d_optimizer
        model.generator_optimizer = g_optimizer
        original_ema_update = model._ema_update

        def update_ema():
            events.append("EMA")
            original_ema_update()

        batches = []

        def next_batch():
            batches.append(1)
            return real, labels

        with patch("methods.nextgan2.torch.rand", return_value=alpha) as draw_alpha:
            with patch.object(model, "_ema_update", side_effect=update_ema):
                model.step(next_batch)

        self.assertEqual(len(batches), 1)
        self.assertEqual(
            draw_alpha.call_count, 1, "D and G must share the same interpolation"
        )
        self.assertEqual(events, ["G", "D", "EMA"])
        torch.testing.assert_close(
            d_optimizer.gradients[0], expected_d_gradient, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            g_optimizer.gradients[0], expected_g_gradient, rtol=1e-12, atol=1e-12
        )
        expected_g = old_bias - 0.02 * expected_g_gradient
        expected_d = old_weight - 0.05 * expected_d_gradient
        torch.testing.assert_close(
            generator.backbone.bias, expected_g, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(field.weight, expected_d, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            model._eval_generator.backbone.bias,
            0.9 * old_bias + 0.1 * expected_g,
            rtol=1e-12,
            atol=1e-12,
        )
        self.assertIn(len(field.calls), (1, 2))
        for actual_query, actual_weight, actual_effective, actual_field in field.calls:
            torch.testing.assert_close(actual_query, fixed_query, rtol=0, atol=0)
            torch.testing.assert_close(actual_weight, old_weight, rtol=0, atol=0)
            torch.testing.assert_close(
                actual_effective, fixed_effective, rtol=1e-12, atol=1e-12
            )
            torch.testing.assert_close(
                actual_field, d_field.detach(), rtol=1e-12, atol=1e-12
            )
        if spectral_norm:
            torch.testing.assert_close(
                field.linear.weight_u, reference_u, rtol=1e-12, atol=1e-12
            )
            torch.testing.assert_close(
                field.linear.weight_v, reference_v, rtol=1e-12, atol=1e-12
            )
            self.assertTrue(
                field.linear.training, "SN mode must be restored after G backward"
            )
        self.assertTrue(field.training)
        self.assertTrue(field.weight.requires_grad)
        self.assertIsNone(field.weight.grad)
        self.assertIsNone(generator.backbone.bias.grad)
        self.assertEqual(len(critic.feature_calls), 2)
        self.assertEqual(critic.normalization_calls, [True, False])

    def test_k1_uses_paper_samples_old_parameters_and_full_payoff_gradient(self):
        self._check_step(spectral_norm=False)

    def test_paired_gradients_share_spectral_normalization_state(self):
        self._check_step(spectral_norm=True)

    def test_k1_accumulation_matches_concatenated_full_payoff(self):
        accumulation = 3
        critic = _Critic()
        critic.critic = _AffineField()
        generator = _Generator()
        model = NextGAN2(
            generator,
            [critic],
            gen_lr=0.02,
            critic_lr=0.05,
            ema_decay=0.9,
            t_sampling=[1.0],
            noise_scale=0,
            grad_accum_steps=accumulation,
            critic_steps=1,
        )
        old_weight = critic.critic.weight.detach().clone()
        old_bias = generator.backbone.bias.detach().clone()
        real_batches = [_fresh_real(index) for index in range(accumulation)]
        alphas = [
            torch.tensor(values, dtype=torch.float64).view(2, 1, 1)
            for values in ([0.17, 0.83], [0.41, 0.29], [0.08, 0.92])
        ]
        joined_real = torch.cat(real_batches)
        joined_alpha = torch.cat(alphas)
        weight = old_weight.clone().requires_grad_(True)
        fake_fixed = old_bias.view(1, 1, -1).expand_as(joined_real)
        query_fixed = joined_alpha * joined_real + (1 - joined_alpha) * fake_fixed
        field_fixed = F.linear(query_fixed, weight, critic.critic.offset)
        critic_loss = (
            0.5
            * (field_fixed - (joined_real - fake_fixed))
            .square()
            .flatten(1)
            .sum(1)
            .mean()
        )
        expected_d_gradient = torch.autograd.grad(critic_loss, weight)[0]
        bias = old_bias.clone().requires_grad_(True)
        fake_live = bias.view(1, 1, -1).expand_as(joined_real)
        query_live = joined_alpha * joined_real + (1 - joined_alpha) * fake_live
        field_live = F.linear(query_live, old_weight, critic.critic.offset)
        generator_loss = (
            (field_live * (joined_real - fake_live) - 0.5 * field_live.square())
            .flatten(1)
            .sum(1)
            .mean()
        )
        expected_g_gradient = torch.autograd.grad(generator_loss, bias)[0]
        events = []
        d_optimizer = _RecordingSGD(critic.critic.weight, 0.05, events, "D")
        g_optimizer = _RecordingSGD(generator.backbone.bias, 0.02, events, "G")
        model.critic_optimizer = d_optimizer
        model.generator_optimizer = g_optimizer
        remaining = iter(real_batches)
        with patch("methods.nextgan2.torch.rand", side_effect=alphas) as draw_alpha:
            model.step(lambda: (next(remaining), torch.tensor([0, 1])))
        self.assertEqual(draw_alpha.call_count, accumulation)
        self.assertEqual(events, ["G", "D"])
        with self.assertRaises(StopIteration):
            next(remaining)
        torch.testing.assert_close(
            d_optimizer.gradients[0], expected_d_gradient, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            g_optimizer.gradients[0], expected_g_gradient, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            d_optimizer.parameter,
            old_weight - 0.05 * expected_d_gradient,
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(
            g_optimizer.parameter,
            old_bias - 0.02 * expected_g_gradient,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_shared_heads_match_finite_difference_and_reuse_alpha(self):
        class NonlinearField(_AffineField):
            def forward(self, labels, tokens, time):
                return super().forward(labels, tokens, time).tanh()

        critics = [_Critic() for _ in range(3)]
        for index, critic in enumerate(critics):
            critic.critic = NonlinearField()
            critic.loss_weight = (0.3, 1.7, 0.8)[index]
            with torch.no_grad():
                critic.critic.matrix.mul_(index + 1)
        model = NextGAN2(
            _Generator(),
            critics,
            gen_lr=0.02,
            critic_lr=0.05,
            ema_decay=0.9,
            t_sampling=[1.0],
            noise_scale=0,
            grad_accum_steps=1,
            critic_steps=1,
        )
        real = torch.tensor(
            [
                [[1.2, -0.8], [0.4, 0.6], [-0.3, 0.2]],
                [[-0.5, 1.4], [0.9, -0.7], [0.1, 1.1]],
            ],
            dtype=torch.float64,
        )
        alphas = [
            torch.tensor(values, dtype=torch.float64).view(2, 1, 1)
            for values in ([0.0, 1.0], [0.17, 0.83], [0.61, 0.29])
        ]
        old_bias = model.generator.backbone.bias.detach().clone()
        weights = [critic.critic.matrix.detach().clone() for critic in critics]

        # Central differences of the mathematical payoff independently check
        # the query and displacement paths through three nonlinear heads.
        def payoff(bias, head_alphas):
            fake = bias.view(1, 1, -1).expand_as(real)
            total = 0.0
            for critic, weight, head_alpha in zip(critics, weights, head_alphas):
                query = head_alpha * real + (1 - head_alpha) * fake
                field = F.linear(query, weight, critic.critic.offset).tanh()
                total += critic.loss_weight * (
                    field * (real - fake) - 0.5 * field.square()
                ).sum((1, 2)).mean()
            return total

        def finite_difference(head_alphas):
            epsilon = 1e-6
            gradient = torch.empty_like(old_bias)
            for coordinate in range(old_bias.numel()):
                delta = torch.zeros_like(old_bias)
                delta[coordinate] = epsilon
                gradient[coordinate] = (
                    payoff(old_bias + delta, head_alphas)
                    - payoff(old_bias - delta, head_alphas)
                ) / (2 * epsilon)
            return gradient

        shared_alphas = [alphas[1]] * len(critics)
        expected_gradient = finite_difference(shared_alphas)
        # The nonlinear fixture distinguishes shared from independent sampling.
        self.assertFalse(torch.allclose(
            expected_gradient, finite_difference(alphas)
        ))
        optimizer = _RecordingSGD(model.generator.backbone.bias, 0.02)
        model.generator_optimizer = optimizer
        with patch("methods.nextgan2.torch.rand", return_value=alphas[1]) as draw_alpha:
            model.step(lambda: (real, torch.tensor([0, 1])))
        self.assertEqual(draw_alpha.call_count, 1)
        torch.testing.assert_close(
            optimizer.gradients[0], expected_gradient, rtol=1e-7, atol=1e-8
        )
        fake = old_bias.view(1, 1, -1).expand_as(real)
        for critic, head_alpha, old_weight in zip(critics, shared_alphas, weights):
            expected_query = head_alpha * real + (1 - head_alpha) * fake
            self.assertEqual(len(critic.critic.calls), 2)
            for actual_query, actual_weight, *_ in critic.critic.calls:
                torch.testing.assert_close(actual_query, expected_query, rtol=0, atol=0)
                torch.testing.assert_close(actual_weight, old_weight, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
