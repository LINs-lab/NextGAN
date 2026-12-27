"""Native TBSM interpolation, displacement and isolated G/tracker gradients."""

import math
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from method.objectives.tbsm import RepresentationScattering
from method.models.tbsm import TBSMVideoModel


class TinyRepresentor(nn.Module):
    feat_dim = 4
    input_domain = "latent"
    layers = (7,)
    feature_input_signature = ("noisy", (0.0, 1000.0), 1.0)

    def sample_noise_timesteps(self, net, latent):
        return latent.new_full((latent.shape[0], 1), 500., dtype=torch.float32)

    def token_grid_shape(self, latent):
        return tuple(latent.shape[2:])

    def extract_latent_tokens_for_layers(self, net, latent, text, *, layers, **kwargs):
        with torch.set_grad_enabled(kwargs["requires_grad"]):
            if "feature_noise" in kwargs:
                sigma = kwargs["timestep"].reshape(-1, 1, 1, 1, 1) / 1000
                latent = (1-sigma)*latent + sigma*kwargs["feature_noise"]
            return {layer: latent.flatten(2).transpose(1, 2) for layer in layers}


class AnalyticTracker(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.3))
        self.calls = []

    def forward(self, text, query, time, mask, *, token_grid_shape):
        self.calls.append((
            text.detach().clone(), query.detach().clone(), time.detach().clone(),
            None if mask is None else mask.detach().clone(), token_grid_shape,
        ))
        return self.scale * query + 0.2


def make_field(lam=0.0, rho=1.0, weight=2.5):
    field = RepresentationScattering(
        TinyRepresentor(), lam, rho,
        {"hidden_dim": 12, "time_dim": 8, "depth": 1, "num_heads": 2,
         "compute_dtype": "fp32"},
        loss_weight=weight,
    )
    field.init_tracker(4)
    return field


def inputs():
    rng = torch.Generator().manual_seed(7)
    return (
        torch.randn(2, 8, 4, generator=rng),
        torch.randn(2, 8, 4, generator=rng).requires_grad_(True),
        torch.randn(2, 3, 4, generator=rng),
        torch.tensor([150.0, 650.0]),
    )


@pytest.mark.parametrize("with_mask", [False, True])
def test_queries_supervision_and_analytic_gradient_isolation(with_mask):
    field = make_field()
    field.tracker = AnalyticTracker()
    real, fake, text, times = inputs()
    mask = torch.tensor([[True, True, False], [True, False, False]]) if with_mask else None
    rng = torch.Generator().manual_seed(31)
    gen, track, metrics = field.compute_loss(
        real, fake, None, text, times, token_grid_shape=(2, 2, 2),
        text_mask=mask, generator=rng,
    )
    r = F.normalize(real, dim=-1) * math.sqrt(4)
    p = F.normalize(fake, dim=-1) * math.sqrt(4)
    expected_rng = torch.Generator().manual_seed(31)
    alpha = torch.rand(2, 1, 1, generator=expected_rng)
    q = alpha * r + (1 - alpha) * p.detach()
    torch.testing.assert_close(rng.get_state(), expected_rng.get_state(), rtol=0, atol=0)
    assert len(field.tracker.calls) == 1
    actual_text, actual_query, actual_times, actual_mask, grid = field.tracker.calls[0]
    torch.testing.assert_close(actual_query, q)
    torch.testing.assert_close(actual_text, text)
    torch.testing.assert_close(actual_times, times)
    assert grid == (2, 2, 2)
    if mask is None:
        assert actual_mask is None
    else:
        torch.testing.assert_close(actual_mask, mask)

    guide = 0.3 * q + 0.2
    raw_gen = F.mse_loss(p, (p + guide).detach())
    displacement = r - p.detach()
    target = displacement
    residual = 0.3 * q + 0.2 - target
    raw_track = residual.square().mean()
    torch.testing.assert_close(metrics["generator"], raw_gen)
    torch.testing.assert_close(metrics["tracker"], raw_track)
    torch.testing.assert_close(gen, raw_gen)
    torch.testing.assert_close(track, raw_track)
    expected_fake_grad = torch.autograd.grad(
        p, fake,
        -2 * guide * field.loss_weight / (guide.numel() * raw_gen.detach().clamp_min(1e-8)),
    )[0]
    gen.backward()
    torch.testing.assert_close(fake.grad, expected_fake_grad)
    assert field.tracker.scale.grad is None
    fake_grad = fake.grad.clone()
    track.backward()
    torch.testing.assert_close(fake.grad, fake_grad, rtol=0, atol=0)
    expected_scale_grad = (2 * residual * q).mean() * field.loss_weight / raw_track.detach()
    torch.testing.assert_close(field.tracker.scale.grad, expected_scale_grad)
    assert all(not value.requires_grad for value in metrics.values())


@pytest.mark.parametrize("lam,rho", [(1.0, 1.0), (0.0, 0.0)])
def test_boundary_weights_use_one_tracker_query(lam, rho):
    field = make_field(lam=lam, rho=rho)
    field.tracker = AnalyticTracker()
    real, fake, text, times = inputs()
    field.compute_loss(real, fake, real * 0.5, text, times, token_grid_shape=(2, 2, 2))
    assert len(field.tracker.calls) == 1
    assert field.tracker.calls[0][1].shape == fake.shape


def test_native_video_step_updates_both_optimizers_without_reference_rollout():
    torch.manual_seed(19)
    field = make_field()
    nn.init.normal_(field.tracker.out_proj.weight, std=0.02)
    model = TBSMVideoModel.__new__(TBSMVideoModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(latent_feature_spatial_pool=(1, 1))
    model.net = nn.Identity()
    model.matchers = nn.ModuleList([field])
    clean = torch.randn(2, 4, 2, 2, 2)
    fake = nn.Parameter(torch.randn_like(clean))
    text = torch.randn(2, 3, 4)
    gen_optimizer = torch.optim.SGD([fake], lr=1e-3)
    tracker_optimizer = torch.optim.AdamW(field.tracker.parameters(), lr=1e-3)
    old_fake = fake.detach().clone()
    old_tracker = {name: p.detach().clone() for name, p in field.tracker.named_parameters()}
    with (
        mock.patch.object(model, "_prepare_conditioned_batch", return_value=(clean, None, None, text, None)),
        mock.patch.object(model, "_simulation_steps", return_value=1),
        mock.patch.object(model, "backward_simulation", return_value=(fake, [torch.ones(2, 1)])) as rollout,
        mock.patch.object(field.tracker, "forward", wraps=field.tracker.forward) as forward,
    ):
        metrics, gen, track = model._compute_step({}, 1)
        assert rollout.call_count == forward.call_count == 1
        assert forward.call_args.args[1].shape[0] == 2
        gen.backward()
        assert fake.grad.abs().sum() > 0 and torch.isfinite(fake.grad).all()
        assert all(p.grad is None for p in field.tracker.parameters())
        fake_grad = fake.grad.clone()
        track.backward()
    torch.testing.assert_close(fake.grad, fake_grad, rtol=0, atol=0)
    assert all(torch.isfinite(p.grad).all() for p in field.tracker.parameters() if p.grad is not None)
    assert all(torch.isfinite(v) for v in metrics.values())
    gen_optimizer.step()
    tracker_optimizer.step()
    assert not torch.equal(fake, old_fake)
    assert any(not torch.equal(p, old_tracker[name]) for name, p in field.tracker.named_parameters())


@pytest.mark.parametrize("option,value", [("generator_tracker_query", "projectile"), ("normalize_v", True)])
def test_retired_query_and_normalization_overrides_are_not_accepted(option, value):
    with pytest.raises(TypeError, match=option):
        RepresentationScattering(TinyRepresentor(), 0.0, 1.0, {}, **{option: value})


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rho", [0.5, 1.0])
def test_native_direction_normalization_preserves_its_special_raw_displacement(dtype, rho):
    real, fake, _, _ = inputs()
    real, fake = real.to(dtype), fake.to(dtype)
    field = make_field(rho=rho)
    r, p, vector = field._scattering_direction(real, fake, None)
    expected = r - p.detach()
    if rho != 1.0:
        expected = expected / (expected.flatten(1).norm(dim=1).view(-1,1,1) + 1e-6) * math.sqrt(8*4)
        torch.testing.assert_close(vector.float().square().flatten(1).mean(1), torch.ones(2), rtol=0.02, atol=1e-5)
    torch.testing.assert_close(vector, expected, rtol=0, atol=0)
    assert not vector.requires_grad and p.requires_grad
    zero = field._scattering_direction(fake.detach(), fake, None)[2]
    assert torch.isfinite(zero).all() and not zero.any()


@pytest.mark.parametrize("prediction_dtype", [torch.float32, torch.bfloat16])
def test_bf16_feature_mse_reduces_in_fp32_without_ambient_autocast(prediction_dtype):
    class LowPrecisionTracker(AnalyticTracker):
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs).to(prediction_dtype)

    field = make_field()
    field.tracker = LowPrecisionTracker()
    real, fake, text, times = inputs()
    fake = fake.detach().to(torch.bfloat16).requires_grad_(True)
    gen, track, _ = field.compute_loss(real.to(torch.bfloat16), fake, None, text, times, token_grid_shape=(2,2,2))
    assert gen.dtype == track.dtype == torch.float32
    gen.backward()
    assert torch.isfinite(fake.grad).all() and fake.grad.abs().max() > 0
    assert field.tracker.scale.grad is None
    before = fake.grad.clone()
    track.backward()
    torch.testing.assert_close(fake.grad, before, rtol=0, atol=0)
    assert torch.isfinite(field.tracker.scale.grad) and field.tracker.scale.grad.abs() > 0
