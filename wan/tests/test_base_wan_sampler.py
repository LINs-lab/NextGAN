"""Base Wan sampling must not depend on absent training-only schedule fields."""

from types import SimpleNamespace
import sys

import pytest
import torch

from scripts import sample_base_wan_dcp as sampler
from method.sampling.euler import FlowEulerSampler


def cli(monkeypatch, tmp_path, *extra):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sample_base_wan_dcp",
            "--tar",
            str(tmp_path / "input.tar"),
            "--output-dir",
            str(tmp_path / "samples"),
            *extra,
        ],
    )


def test_default_configuration_reaches_model_construction_and_preserves_base_weights(
    monkeypatch, tmp_path
):
    cli(monkeypatch, tmp_path)
    args = sampler.parse_args()
    assert args.flow_shift == 3.0
    initialized = []
    monkeypatch.setattr(sampler, "initialize_parallel", initialized.append)
    captured = []

    class ModelConstructionReached(Exception):
        pass

    def capture(model):
        captured.append(model)
        raise ModelConstructionReached

    monkeypatch.setattr(sampler, "instantiate", capture)
    with pytest.raises(ModelConstructionReached):
        sampler.main()
    assert initialized == [1]
    model = captured[0]
    assert "flow_shift" not in model.config
    assert not model.config.lora.enabled and not model.config.matchers
    # Removing the experiment dependency must preserve the model initialized
    # from the original Wan DCP, including tokenizer and conditioning choices.
    from method.configs.experiments.tbsm.wan21_1p3b_videomae import make_config

    previous = make_config().model
    previous.config.fsdp_shard_size = 1
    previous.config.lora.enabled = False
    previous.config.matchers = []
    previous.config.guidance_scale = 1.0
    assert model == previous


@pytest.mark.parametrize("shift", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_euler_shift_fails_before_distributed_setup(
    monkeypatch, tmp_path, shift
):
    cli(monkeypatch, tmp_path, "--flow-shift=" + str(shift))

    def unexpected_setup(*_args):
        raise AssertionError("invalid Euler shift reached GPU setup")

    monkeypatch.setattr(sampler, "initialize_parallel", unexpected_setup)
    with pytest.raises(ValueError, match="flow-shift"):
        sampler.main()


@pytest.mark.parametrize("shift", [3.0, 5.0])
@pytest.mark.parametrize("steps", [1, 4])
def test_euler_trajectory_and_constant_velocity_solution_are_preserved(shift, steps):
    times = []

    def velocity(x, time, _condition):
        times.append(time.detach().clone())
        return torch.full_like(x, 0.25)

    model = SimpleNamespace(sync=lambda value: value, _predict_velocity=velocity)
    noise = torch.linspace(-0.5, 0.5, 16).reshape(1, 2, 2, 2, 2)
    generated = sampler.euler_flow_match(
        model,
        None,
        None,
        num_steps=steps,
        initial_noise=noise,
        guidance_scale=1.0,
        flow_shift=shift,
    )
    torch.testing.assert_close(generated, noise - 0.25)
    schedule = FlowEulerSampler(num_train_timesteps=1000, sigma_max=1.0, sigma_min=0.0)
    schedule.set_timesteps(steps, shift=shift, device="cpu")
    torch.testing.assert_close(torch.cat(times), schedule.timesteps)
