"""The common video routes couple real/fake noising at the frozen Wan boundary."""

import pytest
import torch
from torch import nn
from omegaconf import OmegaConf, open_dict

from method.representations.latent_dit import LatentDiTRepresentor
from method.models.nextgan import GANVideoModel
from method.models.tbsm import TBSMVideoModel
from method.models.nextgan2 import NextGAN2VideoModel
from scripts.preflight import (
    verify_training_recipe,
    prepare_checkpoint_inference,
)
from test_latent_dit_noise import CaptureWan


@pytest.mark.parametrize(
    "model_type", [GANVideoModel, TBSMVideoModel, NextGAN2VideoModel]
)
def test_common_query_couples_noise_time_and_input_vjp(model_type):
    model = model_type.__new__(model_type)
    nn.Module.__init__(model)
    model.net = CaptureWan()
    fields = nn.ModuleList()
    for layer in (0, 1):
        field = nn.Module()
        field.representor = LatentDiTRepresentor(layers=(layer,))
        fields.append(field)
    setattr(model, model.representation_module_name, fields)
    real = torch.ones(3, 4, 1, 2, 2, dtype=torch.bfloat16)
    fake = torch.full(real.shape, 3.0, requires_grad=True)
    query = model._paired_feature_kwargs(real)
    time, epsilon = query["timestep"], query["feature_noise"]
    assert time.shape == (3, 1) and epsilon.dtype == torch.float32
    assert bool(((time >= 0) & (time <= 1000)).all())
    real_tokens = model._represent_latent(
        real, torch.zeros(3, 1, 4), requires_grad=False, **query
    )
    fake_tokens = model._represent_latent(
        fake, torch.zeros(3, 1, 4), requires_grad=True, **query
    )
    sigma = time.reshape(3, 1, 1, 1, 1) / 1000
    (real_input, real_t), (fake_input, fake_t) = model.net.inputs
    torch.testing.assert_close(real_t, time, rtol=0, atol=0)
    torch.testing.assert_close(fake_t, time, rtol=0, atol=0)
    torch.testing.assert_close(real_input, (1 - sigma) * real.float() + sigma * epsilon)
    torch.testing.assert_close(
        fake_input - real_input, (1 - sigma) * (fake - real.float())
    )
    assert all(not value.requires_grad for value in real_tokens)
    sum(value.sum() for value in fake_tokens).backward()
    torch.testing.assert_close(fake.grad, 3 * (1 - sigma).expand_as(fake))


@pytest.mark.parametrize("entry", ["training", "inference"])
@pytest.mark.parametrize(
    "option",
    [
        "v_loss_beta",
        "v_model_guidance_weight",
        "enable_v_head",
        "clean_timestep",
        "clean_range",
    ],
)
def test_retired_options_fail_before_gpu(entry, option, tmp_path):
    from method.configs.experiments.nextgan.wan21_1p3b_latent_dit import (
        make_config,
    )

    cfg = make_config()
    if option == "enable_v_head":
        with open_dict(cfg.model.config.net):
            cfg.model.config.net.enable_v_head = False
    elif option.startswith("v_"):
        with open_dict(cfg.model.config):
            cfg.model.config[option] = 0.0
    else:
        rep = cfg.model.config.discriminators[0]["representor"]
        rep[
            "clean_timestep" if option == "clean_timestep" else "noise_timestep_range"
        ] = 500.0 if option == "clean_timestep" else None
    with pytest.raises(ValueError, match="Unsupported|retired"):
        if entry == "training":
            verify_training_recipe(cfg)
        else:
            prepare_checkpoint_inference(cfg, tmp_path, num_frames=81)


@pytest.mark.parametrize("option,value", [
    ("noise_timestep_range", [0.0, 1000.0]),
    ("noise_timestep_range", [0.0, 500.0]),
    ("noise_flow_shift", 1.0),
    ("noise_flow_shift", 5.0),
])
def test_latent_adapter_has_no_noise_distribution_selectors(option, value):
    with pytest.raises(TypeError, match=option):
        LatentDiTRepresentor(**{option: value})


def test_latent_adapter_retains_full_uniform_time_and_paired_policy():
    adapter = LatentDiTRepresentor()
    assert adapter.feature_input_signature == ("noisy", (0.0, 1000.0), 1.0)
    latent = torch.zeros(128, 4, 1, 1, 1)
    torch.manual_seed(731)
    expected = 1000.0 * torch.rand(128, 1, dtype=torch.float32)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(731)
    observed = adapter.sample_noise_timesteps(CaptureWan(), latent)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
    assert bool(((observed >= 0) & (observed <= 1000)).all())


@pytest.mark.parametrize("spatial_pool", [(True, 1), (0, 1), (1.5, 1), (1,), (1, 1, 1)])
def test_latent_preflight_rejects_invalid_pool_before_gpu(spatial_pool, tmp_path):
    from method.configs.experiments.nextgan.wan21_1p3b_latent_dit import make_config

    cfg = make_config()
    # Old saved configs and forced overrides can bypass the typed tuple.
    cfg.model.config = OmegaConf.create(
        OmegaConf.to_container(cfg.model.config), flags={"allow_objects": True}
    )
    cfg.model.config.latent_feature_spatial_pool = spatial_pool
    with pytest.raises(ValueError, match="spatial_pool"):
        verify_training_recipe(cfg)
    with pytest.raises(ValueError, match="spatial_pool"):
        prepare_checkpoint_inference(cfg, tmp_path, num_frames=81)


def test_nextgan2_preflight_rejects_bool_pool_before_gpu():
    from method.configs.builders.nextgan2 import make_config

    cfg = make_config()
    cfg.model.config = OmegaConf.create(
        OmegaConf.to_container(cfg.model.config), flags={"allow_objects": True}
    )
    cfg.model.config.latent_feature_spatial_pool = (True, 1)
    with pytest.raises(ValueError, match="spatial_pool"):
        verify_training_recipe(cfg)


@pytest.mark.parametrize(
    "entry,guidance_scale",
    [
        ("sample_gan_checkpoint", float("nan")),
        ("sample_checkpoint", float("inf")),
        ("generate_vbench", float("-inf")),
    ],
)
def test_sampling_rejects_nonfinite_guidance_before_distributed_setup(
    entry, guidance_scale, monkeypatch, tmp_path
):
    import importlib
    import sys

    sampler = importlib.import_module("scripts." + entry)
    argv = [entry, "--checkpoint", str(tmp_path), "--output-dir", str(tmp_path / "out")]
    if entry == "sample_gan_checkpoint":
        argv.extend(["--prompt", "test"])
    elif entry == "generate_vbench":
        argv.extend(["--group-index", "0", "--group-count", "1"])
    monkeypatch.setattr(sys, "argv", argv)
    args = sampler.parse_args()
    recipe = importlib.import_module(args.config_module)
    cfg = recipe.make_config()
    cfg.model.config.guidance_scale = guidance_scale
    if hasattr(args, "guidance_scale"):
        args.guidance_scale = guidance_scale
    monkeypatch.setattr(recipe, "make_config", lambda: cfg)
    monkeypatch.setattr(sampler, "parse_args", lambda: args)

    def unexpected_init(*_args):
        raise AssertionError("nonfinite guidance reached distributed initialization")

    monkeypatch.setattr(
        sampler,
        "_initialize_parallel" if entry == "generate_vbench" else "initialize_parallel",
        unexpected_init,
    )
    with pytest.raises(ValueError, match="guidance_scale must be finite"):
        sampler.main()


def test_training_rejects_nonfinite_guidance():
    from method.configs.builders.nextgan2 import make_config

    cfg = make_config()
    cfg.model.config.guidance_scale = float("nan")
    with pytest.raises(ValueError, match="guidance_scale must be finite"):
        verify_training_recipe(cfg)


@pytest.mark.parametrize("guidance_scale", [-1.0, 0.0, 1.0, 5.0])
def test_preflight_preserves_finite_guidance_values(guidance_scale):
    from method.configs.builders.nextgan2 import make_config

    cfg = make_config()
    cfg.model.config.guidance_scale = guidance_scale
    verify_training_recipe(cfg)


@pytest.mark.parametrize("loss_mode", ["logistic", "nextgan"])
def test_distributed_smoke_fixture_noisy_batch_and_phase_gradients_on_cpu(loss_mode):
    # CUDA skips must not hide retired fixture interfaces. Exercise the same
    # production batch/feature/objective chain locally before its GPU wrapper.
    from test_gan_schedule_distributed import _TinyDistributedGAN

    model = _TinyDistributedGAN(
        torch.device("cpu"), torch.float32, loss_mode, sharded=False
    )
    metrics, discriminator_loss, state = model._compute_discriminator_step(
        {"batch_id": 1},
        iteration=0,
    )
    assert torch.isfinite(discriminator_loss)
    discriminator_loss.backward()
    assert all(p.grad is None for p in model.net.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.discriminators.parameters()
    )
    # The real tracker starts with a zero output projection. Complete its
    # first D update so G has a nonzero energy-input gradient to follow.
    model.optimizer_dict["discriminator"].step()
    model.zero_grad(set_to_none=True)
    metrics, generator_loss = model._compute_generator_step(state)
    generator_loss.backward()
    assert torch.isfinite(generator_loss)
    assert all(p.grad is None for p in model.discriminators.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.net.parameters()
    )
    torch.testing.assert_close(metrics["gan_generator_loss"], generator_loss.detach())
