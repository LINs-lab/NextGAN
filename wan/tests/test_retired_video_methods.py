"""Retired model identities must fail before training or sampling initializes GPUs."""

import importlib
import sys
from types import SimpleNamespace

import pytest

from method.configs.builders.nextgan2 import make_config
from scripts.preflight import (
    prepare_checkpoint_inference,
    verify_training_recipe,
)


RETIRED_TARGETS = [
    "method.models.feature_dmd_video.FeatureDMDVideoModel",
    "method.models.feature_dmd_5to1_video.FeatureDMD5To1VideoModel",
    "method.models.standard_dmd_5to1_video.StandardDMD5To1VideoModel",
    "method.models.latent_dmd_5to1_video.LatentDMD5To1VideoModel",
    "method.models.tbsm_variational_video.VariationalTBSMVideoModel",
]


@pytest.mark.parametrize("target,error,message", [
    *((target, ValueError, "Retired video method target") for target in RETIRED_TARGETS),
    ("rcm.models.nextgan2_video.NextGAN2VideoModel", ModuleNotFoundError, "No module named"),
    ("third_party.rcm.models.t2v_model_distill_rcm.T2VDistillModel_rCM", ModuleNotFoundError, "No module named"),
    ("method.models.gan.GANVideoModel", ModuleNotFoundError, "No module named"),
    ("method.models.representation_base.WanVideoModelBase", AttributeError, "WanVideoModelBase"),
])
@pytest.mark.parametrize(
    "entry",
    [
        "train",
        "sample_checkpoint",
        "sample_gan_checkpoint",
        "generate_vbench",
    ],
)
def test_unavailable_string_target_fails_before_distributed_initialization(
    target, error, message, entry, monkeypatch, tmp_path
):
    module = importlib.import_module("scripts." + entry)
    config = make_config()
    config.model._target_ = target
    monkeypatch.setenv("WORLD_SIZE", "4")

    def unexpected_init(*_args):
        raise AssertionError("retired method reached distributed initialization")

    if entry == "train":
        monkeypatch.setattr(module.distributed, "init", unexpected_init)
        with pytest.raises(error, match=message):
            module.launch(config, SimpleNamespace())
        return
    argv = [
        entry,
        "--checkpoint",
        str(tmp_path / "checkpoint"),
        "--output-dir",
        str(tmp_path / "samples"),
    ]
    if entry == "sample_gan_checkpoint":
        argv += ["--prompt", "test"]
    if entry == "generate_vbench":
        argv += ["--group-index", "0", "--group-count", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    args = module.parse_args()
    monkeypatch.setattr(module, "parse_args", lambda: args)
    monkeypatch.setattr(
        importlib.import_module(args.config_module), "make_config", lambda: config
    )
    init_name = (
        "_initialize_parallel"
        if entry == "generate_vbench"
        else "initialize_parallel"
    )
    monkeypatch.setattr(module, init_name, unexpected_init)
    with pytest.raises(error, match=message):
        module.main()


@pytest.mark.parametrize("target", RETIRED_TARGETS)
def test_cached_retired_class_target_is_rejected_without_importing_its_module(
    tmp_path, target
):
    # A long-lived process may still hold a class loaded before its file retired.
    config = make_config()
    module, name = target.rsplit(".", 1)
    config.model._target_ = type(name, (), {"__module__": module})
    with pytest.raises(ValueError, match="Retired video method target"):
        verify_training_recipe(config, world_size=4)
    with pytest.raises(ValueError, match="Retired video method target"):
        prepare_checkpoint_inference(config, tmp_path, num_frames=81)
