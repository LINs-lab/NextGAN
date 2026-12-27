"""Public NextGAN names and the two retained external-encoder combinations."""

import importlib
import sys
from unittest.mock import patch

import pytest
import torch
from omegaconf import open_dict

from method.configs.builders.logistic import make_config
from scripts.preflight import prepare_checkpoint_inference, verify_training_recipe


@pytest.mark.parametrize("module", [
    "experiments.nextgan.wan21_1p3b_dinov3_vjepa2_videomaev2",
    "experiments.nextgan.wan21_14b_dinov3_vjepa2_videomaev2",
])
def test_retained_triple_uses_nextgan_and_keeps_original_discriminator_order(module):
    cfg = importlib.import_module("method.configs." + module).make_config()
    assert cfg.model.config.loss_mode == "nextgan"
    assert "grad_penalty_weight" not in cfg.model.config
    types = [field["representor"]["type"] for field in cfg.model.config.discriminators]
    assert types == ["dinov3", "vjepa2", "videomae_v2"]
    assert not cfg.checkpoint.load_path
    assert "nextgan" in cfg.job.name


@pytest.mark.parametrize("entry", ["training", "inference", "gan_sampler"])
@pytest.mark.parametrize("retired", ["gan_gp", "gradient_matching", "grad_penalty_weight"])
def test_retired_configuration_fails_before_distributed_setup(entry, retired, monkeypatch, tmp_path):
    cfg = make_config()
    if retired in {"gan_gp", "gradient_matching"}:
        cfg.model.config.loss_mode = retired
    else:
        # Simulate an old saved/unstructured config bypassing today's schema.
        with open_dict(cfg.model.config):
            cfg.model.config.grad_penalty_weight = 0.
    if entry == "training":
        with pytest.raises(ValueError, match="Retired|retired|Unsupported"):
            verify_training_recipe(cfg)
    elif entry == "inference":
        with pytest.raises(ValueError, match="Retired|retired|Unsupported"):
            prepare_checkpoint_inference(cfg, tmp_path, num_frames=81)
    else:
        from scripts import sample_gan_checkpoint as sampler
        monkeypatch.setattr(sys, "argv", ["sample", "--checkpoint", str(tmp_path),
                                           "--output-dir", str(tmp_path / "out"), "--prompt", "test"])
        args = sampler.parse_args()
        monkeypatch.setattr(sampler, "parse_args", lambda: args)
        monkeypatch.setattr(importlib.import_module(args.config_module), "make_config", lambda: cfg)
        def unexpected_init(*_args):
            raise AssertionError("retired objective reached distributed initialization")
        monkeypatch.setattr(sampler, "initialize_parallel", unexpected_init)
        with pytest.raises(ValueError, match="Retired|retired|Unsupported"):
            sampler.main()


def test_public_nextgan_latent_config_has_no_gp_dependency():
    cfg = importlib.import_module("method.configs.builders.nextgan_latent").make_config()
    assert cfg.model.config.loss_mode == "nextgan"
    assert cfg.model.config.discriminators[0]["representor"]["type"] == "latent_dit"
    assert "grad_penalty_weight" not in cfg.model.config


@pytest.mark.parametrize("loss_mode", ["gradient_matching", "gan_gp", "unknown"])
def test_factory_rejects_retired_or_unknown_objective_before_building_representors(loss_mode):
    from method.objectives.discriminator_factory import build_discriminators

    with patch("method.objectives.discriminator_factory.build_representation_modules") as build:
        with pytest.raises(ValueError, match="loss_mode"):
            build_discriminators([], torch.device("cpu"), loss_mode=loss_mode)
    build.assert_not_called()
