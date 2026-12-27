"""Noisy feature/time alignment, input gradients and real CP collectives."""

from datetime import timedelta
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from method.representations.latent_dit import LatentDiTRepresentor


class CaptureWan(nn.Module):
    dim = 4
    num_layers = 3
    patch_size = (1, 1, 1)
    _cp_group = None

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward_features(self, x_B_C_T_H_W, timesteps_B_T, crossattn_emb, **kwargs):
        self.inputs.append((x_B_C_T_H_W, timesteps_B_T))
        tokens = x_B_C_T_H_W.flatten(2).transpose(1, 2)
        return {layer: tokens * (layer + 1) for layer in kwargs["return_layers"]}


def extract(representor, model, latent, **kwargs):
    return representor.extract_latent_tokens(
        model, latent, torch.zeros(latent.shape[0], 1, 4), **kwargs,
    )


def test_noised_input_matches_time_and_input_gradient():
    model = CaptureWan()
    representor = LatentDiTRepresentor(layers=(0,))
    latent = torch.randn(2, 4, 1, 2, 2, requires_grad=True)
    original = latent.detach().clone()
    time = torch.tensor([250.0, 750.0])
    strength = time.reshape(2, 1, 1, 1, 1) / 1000
    with mock.patch("torch.randn", return_value=torch.full_like(latent, 2)):
        output = extract(representor, model, latent, timestep=time, requires_grad=True)
    value, observed_time = model.inputs[-1]
    torch.testing.assert_close(value, (1 - strength) * original + 2 * strength)
    torch.testing.assert_close(observed_time, time[:, None])
    output.sum().backward()
    torch.testing.assert_close(latent.grad, (1 - strength).expand_as(latent))
    torch.testing.assert_close(latent, original)


@pytest.mark.parametrize("time", [250., 1000.])
def test_shared_noise_couples_mixed_dtypes_and_keeps_fake_gradient(time):
    model = CaptureWan()
    representor = LatentDiTRepresentor(layers=(0,))
    real = torch.ones(2, 4, 1, 2, 2, dtype=torch.bfloat16)
    fake = torch.full(real.shape, 3., requires_grad=True)
    noise = torch.randn(real.shape)
    timestep = torch.full((2, 1), time)
    with mock.patch("torch.randn", side_effect=AssertionError("must reuse supplied noise")):
        extract(representor, model, real, timestep=timestep,
                feature_noise=noise, requires_grad=False)
        output = extract(representor, model, fake, timestep=timestep,
                         feature_noise=noise, requires_grad=True)
    real_input, fake_input = model.inputs[-2][0], model.inputs[-1][0]
    strength = time / 1000
    torch.testing.assert_close(real_input, (1-strength)*real.float()+strength*noise)
    torch.testing.assert_close(fake_input-real_input, (1-strength)*(fake-real.float()))
    if time == 1000:
        torch.testing.assert_close(real_input, fake_input, rtol=0, atol=0)
    output.sum().backward()
    torch.testing.assert_close(fake.grad, torch.full_like(fake, 1-strength))


def test_random_time_range_per_sample_and_reproducible_rng():
    model = CaptureWan()
    representor = LatentDiTRepresentor(layers=(0,))
    latent = torch.zeros(64, 4, 1, 1, 2)
    torch.manual_seed(123)
    first = extract(representor, model, latent, requires_grad=False)
    first_time = model.inputs[-1][1]
    assert first_time.shape == (64, 1) and first_time.dtype == torch.float32
    assert bool(((first_time >= 0) & (first_time <= 1000)).all())
    assert torch.unique(first_time).numel() == 64
    second = extract(representor, model, latent, requires_grad=False)
    assert not torch.equal(first_time, model.inputs[-1][1])
    assert not torch.equal(first, second)
    torch.manual_seed(123)
    replay = extract(representor, model, latent, requires_grad=False)
    torch.testing.assert_close(first, replay, rtol=0, atol=0)
    assert not replay.requires_grad


def test_noisy_features_support_second_order_input_gradient():
    model = CaptureWan()
    representor = LatentDiTRepresentor(layers=(0,))
    latent = torch.randn(2, 4, 1, 1, 2, requires_grad=True)
    output = extract(
        representor, model, latent, timestep=torch.full((2,), 500.0), requires_grad=True,
    )
    first = torch.autograd.grad(output.square().sum(), latent, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), latent)[0]
    torch.testing.assert_close(second, torch.full_like(latent, 0.5))


@pytest.mark.parametrize("time", [torch.tensor([-1.0, 250.0]), torch.tensor([1000.1, 250.0]), torch.tensor([250.0])])
def test_invalid_explicit_noisy_time_rejected(time):
    model = CaptureWan()
    representor = LatentDiTRepresentor(layers=(0,))
    with pytest.raises(ValueError, match="timestep"):
        extract(representor, model, torch.ones(2, 4, 1, 1, 2), timestep=time, requires_grad=False)


def test_noisy_default_and_zero_noise_endpoint():
    model = CaptureWan()
    latent = torch.randn(2, 4, 1, 1, 2, requires_grad=True)
    representor = LatentDiTRepresentor(layers=(0,))
    assert representor.feature_input_signature == ("noisy", (0.0, 1000.0), 1.0)
    assert not hasattr(representor, "noise_timestep_range")
    assert not hasattr(representor, "noise_flow_shift")
    # Zero remains a valid endpoint of the noisy policy, rather than a
    # separately configurable clean-feature distribution.
    zero_time = torch.zeros(2, 1)
    output = extract(representor, model, latent, timestep=zero_time, requires_grad=True)
    torch.testing.assert_close(model.inputs[-1][0], latent)
    torch.testing.assert_close(model.inputs[-1][1], torch.zeros(2, 1))
    torch.testing.assert_close(
        torch.autograd.grad(output.sum(), latent)[0], torch.ones_like(latent), rtol=0, atol=0,
    )
    with torch.no_grad():
        detached = extract(representor, model, latent, timestep=zero_time, requires_grad=True)
    assert not detached.requires_grad


@pytest.mark.parametrize("options", [
    {"noise_timestep_range": (0.0, 1000.0)},
    {"noise_timestep_range": None},
    {"noise_flow_shift": 1.0},
    {"clean_timestep": 500.0},
])
def test_removed_noise_selectors_are_rejected_including_old_defaults(options):
    with pytest.raises(TypeError, match=next(iter(options))):
        LatentDiTRepresentor(**options)


def _cp_worker(rank, init_file):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2,
        init_method=f"file://{init_file}", timeout=timedelta(seconds=45),
    )
    try:
        # Deliberately different local RNG states: seed broadcast must align
        # both the random timestep and full-latent Gaussian noise.
        torch.manual_seed(100 + rank)
        model = CaptureWan()
        model._cp_group = dist.group.WORLD
        representor = LatentDiTRepresentor(layers=(0,))
        latent = torch.ones(3, 4, 1, 2, 2, requires_grad=True)
        paired_t = representor.sample_noise_timesteps(model, latent)
        output = extract(
            representor, model, latent, timestep=paired_t, requires_grad=True, gather_context_parallel=False,
        )
        noisy, time = model.inputs[-1]
        for tensor in (noisy.detach(), time):
            gathered = [torch.empty_like(tensor) for _ in range(2)]
            dist.all_gather(gathered, tensor)
            torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        output.sum().backward()
        expected = (1 - time / 1000).reshape(3, 1, 1, 1, 1).expand_as(latent)
        torch.testing.assert_close(latent.grad, expected)
    finally:
        dist.destroy_process_group()


def test_context_parallel_noise_and_time_agree(tmp_path):
    mp.spawn(_cp_worker, args=(str(tmp_path / "cp-init"),), nprocs=2, join=True)


def test_pure_noise_endpoint_matches_time_and_zero_input_gradient():
    model = CaptureWan()
    latent = torch.randn(2, 4, 1, 2, 2, requires_grad=True)
    noise = torch.full_like(latent, 2)
    for explicit in (None, torch.full((2,), 1000.0)):
        representor = LatentDiTRepresentor(layers=(0,))
        with (
            mock.patch("torch.rand", return_value=torch.ones(2, 1)),
            mock.patch("torch.randn", return_value=noise),
        ):
            output = extract(representor, model, latent, timestep=explicit, requires_grad=True)
        torch.testing.assert_close(model.inputs[-1][0], noise)
        torch.testing.assert_close(model.inputs[-1][1], torch.full((2, 1), 1000.0))
        torch.testing.assert_close(torch.autograd.grad(output.sum(), latent)[0], torch.zeros_like(latent))


def test_full_uniform_time_and_independent_noise_without_pairing():
    model = CaptureWan()
    r = LatentDiTRepresentor(layers=(0,))
    x = torch.ones(64,4,1,1,2, requires_grad=True)
    torch.manual_seed(32)
    u = torch.rand((64,1))
    torch.manual_seed(32)
    t = r.sample_noise_timesteps(model, x)
    torch.testing.assert_close(t, 1000 * u, rtol=0, atol=0)
    real, tr = r._prepare_feature_input(model, x.detach(), t)
    fake, tf = r._prepare_feature_input(model, x, t)
    torch.testing.assert_close(tr, tf, rtol=0, atol=0)
    assert not torch.equal(real, fake)
    fake.sum().backward()
    torch.testing.assert_close(x.grad, (1-t/1000).reshape(64,1,1,1,1).expand_as(x))
