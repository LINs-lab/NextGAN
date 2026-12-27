"""Independent VJP regression, retained after removing raw-feature ablation recipes."""

import pytest
import torch
from torch import nn

from method.objectives.nextgan2 import _RecomputeTracker, fixed_tracker, nextgan2_generator_loss


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize(
    "scale,time", [(1.0, 1000.0), (2.0, 1000.0), (1.0, 275.0), (2.0, 275.0)]
)
def test_recomputed_tracker_preserves_wrapped_field_value_and_derivative(
    amp, scale, time
):
    class TimeTracker(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(6, 6) * 0.1)

        def forward(self, text, query, timestep, text_mask=None, *, token_grid_shape):
            return (query @ self.weight) * (timestep / 1000).view(-1, 1, 1)

    torch.manual_seed(91)
    tracker = TimeTracker()
    real = torch.randn(2, 4, 6)
    fake = torch.randn_like(real, requires_grad=True)
    text = torch.randn(2, 2, 3)
    alpha = torch.rand(2, 1, 1, generator=torch.Generator().manual_seed(8))
    query = alpha * real + (1 - alpha) * fake
    timestep = query.new_full((query.shape[0],), time)
    frozen = {
        name: value.detach().clone() for name, value in tracker.state_dict().items()
    }
    with (
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp),
        fixed_tracker(tracker),
    ):
        # Match the FP32 field wrapper while preserving its outer scale graph.
        with torch.autocast("cpu", enabled=False):
            predicted = scale * _RecomputeTracker(tracker)(
                text, query, timestep, token_grid_shape=(1, 2, 2)
            )
        loss = nextgan2_generator_loss(predicted, real - fake)
    actual = torch.autograd.grad(loss, fake)[0]
    reference = fake.detach().clone().requires_grad_()
    field = ((alpha * real + (1 - alpha) * reference) @ tracker.weight.detach()) * (
        scale * time / 1000
    )
    expected_loss = (2 * field * (real - reference) - field.square()).mean()
    expected = torch.autograd.grad(expected_loss, reference)[0]
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(actual, expected)
    assert all(parameter.grad is None for parameter in tracker.parameters())
    for name, value in tracker.state_dict().items():
        torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)


@pytest.mark.parametrize("amp", [False, True])
def test_retained_nextgan2_whitening_raw_bearing_and_full_generator_derivative(amp):
    """Keep the selected field's complete math covered after retiring raw/Split tests."""
    from method.objectives.nextgan2 import NextGAN2Scattering

    class Representor(nn.Module):
        feat_dim = 4

    class AnalyticTracker(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 4) * 0.4)
            self.register_buffer("training_calls", torch.zeros((), dtype=torch.long))
            self.calls = []

        def forward(self, text, query, timestep, text_mask=None, *, token_grid_shape):
            assert token_grid_shape == (1, 2, 2)
            if self.training:
                self.training_calls.add_(1)
            self.calls.append((self.training, timestep.detach().clone()))
            return (
                query @ self.weight
                + text.mean(1, keepdim=True)
                + timestep[:, None, None] / 1000
            )

    torch.manual_seed(173)
    field = NextGAN2Scattering(Representor(), tracker={"compute_dtype": "fp32"})
    field.tracker = AnalyticTracker()
    real = torch.randn(2, 4, 4, requires_grad=True)
    fake = torch.randn(2, 4, 4, requires_grad=True)
    text = torch.randn(2, 3, 4, requires_grad=True)
    grid = (1, 2, 2)
    field.compute_tracker_loss(real, fake, text, token_grid_shape=grid)
    frozen = {
        name: value.detach().clone() for name, value in field.state_dict().items()
    }
    torch.testing.assert_close(field.mu_ema, real.detach().mean((0, 1)))
    torch.testing.assert_close(field.x2_ema, real.detach().square().mean((0, 1)))

    # Change real inputs for G: its phase must reuse the initialized EMA statistics.
    generator_real = real + 2
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        loss, _ = field.compute_generator_loss(
            generator_real,
            fake,
            text,
            token_grid_shape=grid,
            generator=torch.Generator().manual_seed(8),
        )
    actual, real_grad, text_grad = torch.autograd.grad(
        loss, (fake, real, text), allow_unused=True
    )
    reference_fake = fake.detach().clone().requires_grad_()
    mu = frozen["mu_ema"]
    std = (frozen["x2_ema"] - mu.square()).clamp_min(1e-5).sqrt()
    normalized_real = (
        torch.nn.functional.normalize((generator_real.detach() - mu) / std, dim=-1) * 2
    )
    normalized_fake = (
        torch.nn.functional.normalize((reference_fake - mu) / std, dim=-1) * 2
    )
    alpha = torch.rand(2, 1, 1, generator=torch.Generator().manual_seed(8))
    query = alpha * normalized_real + (1 - alpha) * normalized_fake
    predicted = (
        query @ frozen["tracker.weight"] + text.detach().mean(1, keepdim=True) + 1
    )
    reference_loss = (
        2 * predicted * (normalized_real - normalized_fake) - predicted.square()
    ).mean()
    expected = torch.autograd.grad(reference_loss, reference_fake)[0]
    torch.testing.assert_close(loss, reference_loss)
    torch.testing.assert_close(actual, expected)
    assert actual.norm() > 0 and real_grad is None and text_grad is None
    assert all(
        parameter.grad is None and parameter.requires_grad
        for parameter in field.tracker.parameters()
    )
    assert field.tracker.training
    assert [training for training, _ in field.tracker.calls] == [True, False, False]
    for _, timestep in field.tracker.calls:
        torch.testing.assert_close(timestep, torch.full((2,), 1000.0))
    for name, value in field.state_dict().items():
        torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)


def test_real_feature_ema_updates_once_per_tracker_batch_and_initialization_preserves_rng():
    torch.manual_seed(99)
    state = torch.get_rng_state()
    from method.objectives.nextgan2 import NextGAN2Scattering
    from fixtures.nextgan2_runtime import IdentityRepresentor

    field = NextGAN2Scattering(
        IdentityRepresentor(),
        ema_beta=0.9,
        tracker=dict(
            hidden_dim=12, time_dim=8, depth=1, num_heads=2, compute_dtype="fp32"
        ),
    )
    field.init_tracker(4)
    torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)
    assert all(p.dtype == torch.float32 for p in field.tracker.parameters())
    a, b = torch.randn(2, 8, 4), torch.randn(2, 8, 4)
    field._features(a, b, generator_phase=False)
    r, p = field._features(b, a, generator_phase=True)
    torch.testing.assert_close(field._bearing(r, p), r - p, rtol=0, atol=0)
    torch.testing.assert_close(field.mu_ema, a.mean((0, 1)))
    torch.testing.assert_close(field.x2_ema, a.square().mean((0, 1)))
    field._features(b, a, generator_phase=True)
    torch.testing.assert_close(field.mu_ema, a.mean((0, 1)))
    field._features(b, a, generator_phase=False)
    torch.testing.assert_close(
        field.mu_ema, 0.9 * a.mean((0, 1)) + 0.1 * b.mean((0, 1))
    )
    torch.testing.assert_close(
        field.x2_ema, 0.9 * a.square().mean((0, 1)) + 0.1 * b.square().mean((0, 1))
    )


def test_fixed_tracker_restores_parameter_and_module_flags_after_exception():
    tracker = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.1))
    tracker[1].eval()
    tracker[0].bias.requires_grad_(False)
    with pytest.raises(RuntimeError, match="exception"):
        with fixed_tracker(tracker):
            assert not tracker.training
            raise RuntimeError("exception")
    assert tracker.training and not tracker[1].training
    assert not tracker[0].bias.requires_grad


def test_signed_raw_field_loss_and_zero_displacement_have_finite_gradients():
    displacement = torch.tensor([[[1.0, -1.0]]])
    field = (3 * displacement).requires_grad_()
    loss = nextgan2_generator_loss(field, displacement)
    assert loss.item() == -3
    loss.backward()
    torch.testing.assert_close(field.grad, displacement - field.detach())
    fake = torch.ones(2, 8, 4, requires_grad=True)
    raw = fake.detach() - fake
    nextgan2_generator_loss(torch.ones_like(raw), raw).backward()
    assert torch.isfinite(fake.grad).all()
