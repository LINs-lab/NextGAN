"""Public sampling must load the matching complete NextGAN2 model and EMA state."""

import importlib
import copy
from pathlib import Path
import pickle
import sys

import pytest

from method.checkpointing.distributed import VideoCheckpointer
from method.configs.builders.nextgan2 import make_config
from scripts.preflight import prepare_checkpoint_inference, verify_config


ROOT = Path(__file__).resolve().parents[1]
RECIPES = sorted("experiments.nextgan2." + p.stem
                 for p in (ROOT / "method/configs/experiments/nextgan2").glob("wan21_*.py"))
ENTRIES = ("sample_checkpoint", "generate_vbench")


def arguments(entry, monkeypatch, tmp_path, *extra):
    module = importlib.import_module("scripts." + entry)
    argv = [entry, "--checkpoint", str(tmp_path / "iter_000001000"),
            "--output-dir", str(tmp_path / "samples")]
    if entry == "generate_vbench":
        argv += ["--group-index", "0", "--group-count", "1"]
    monkeypatch.setattr(sys, "argv", argv + list(extra))
    return module, module.parse_args()


def prepare(module, args):
    if module.__name__.endswith("sample_checkpoint"):
        return module.prepare_config(args, args.steps)
    return module.prepare_config(args)[0]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("recipe", RECIPES)
def test_all_public_recipes_keep_full_fields_and_strict_model_only_checkpoint(entry, recipe, monkeypatch, tmp_path):
    module, args = arguments(entry, monkeypatch, tmp_path, "--config-module", "method.configs." + recipe)
    config = prepare(module, args)
    expected = importlib.import_module("method.configs." + recipe).make_config()
    assert config.model._target_ is expected.model._target_
    assert config.model.config.matchers == expected.model.config.matchers
    for actual, original in zip(config.model.config.matchers, expected.model.config.matchers, strict=True):
        rep = actual["representor"]
        assert rep == original["representor"]
        if rep["type"] == "latent_dit":
            assert tuple(rep["layers"]) in {(7,), (11,), (15,)}
        assert "noise_timestep_range" not in rep and "noise_flow_shift" not in rep
        assert actual["tracker"]["compute_dtype"] == "fp32"
        assert set(actual["params"]) == {"ema_beta", "tracker_init_seed"}
    assert "pair_feature_noise" not in config.model.config
    assert config.checkpoint.strict_resume and not config.checkpoint.load_training_state
    checkpointer = VideoCheckpointer(config.checkpoint, config.job)
    keys, path = checkpointer.keys_to_resume_during_load()
    assert keys == {"model"} and path == str(args.checkpoint)


@pytest.mark.parametrize("combination,field_count", [
    ("internvideo_next_dinov3", 2), ("dinov3_vjepa2_videomaev2", 3),
])
def test_nextgan2_video_preflight_reports_clean_inputs_and_rejects_noise_fields(combination, field_count):
    from omegaconf import open_dict

    cfg = importlib.import_module(
        f"method.configs.experiments.nextgan2.wan21_1p3b_{combination}"
    ).make_config()
    report = verify_config(cfg)
    assert report["fields"] == field_count
    assert report["shared_time"] is False and report["shared_gaussian"] is False
    assert report["noise_range"] is None and report["noise_shift"] is None
    for key, value in (("noise_timestep_range", [0, 1000]), ("noise_flow_shift", 1.0)):
        invalid = copy.deepcopy(cfg)
        with open_dict(invalid.model.config.matchers[0]["representor"]):
            invalid.model.config.matchers[0]["representor"][key] = value
        with pytest.raises(ValueError, match="Unsupported.*representor.*noise_"):
            verify_config(invalid)


@pytest.mark.parametrize("entry", ENTRIES)
def test_default_sampling_recipe_is_retained_shared_noise(entry, monkeypatch, tmp_path):
    module, args = arguments(entry, monkeypatch, tmp_path)
    assert args.config_module == "method.configs.experiments.nextgan2.wan21_1p3b"
    config = prepare(module, args)
    assert config.checkpoint.strict_resume and args.num_frames == 81
    assert config.model.config.matchers


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("invalid", ["f33", "unpaired", "legacy_option", "retired_target", "tracker_dtype",
                                    "noise_half", "noise_shifted"])
def test_out_of_scope_inference_fails_before_parallel_initialization(entry, invalid, monkeypatch, tmp_path):
    module, args = arguments(entry, monkeypatch, tmp_path)
    if invalid == "f33":
        args.num_frames = 33
    else:
        recipe = importlib.import_module(args.config_module)
        config = make_config()
        from omegaconf import OmegaConf
        if invalid == "retired_target":
            config.model._target_ = "method.models.nextgan2_split_feature_video.NextGAN2SplitFeatureVideoModel"
        elif invalid == "tracker_dtype":
            config.model.config.matchers[0]["tracker"]["compute_dtype"] = "bf16"
        elif invalid == "noise_half":
            config.model.config.matchers[0]["representor"]["noise_timestep_range"] = [0, 500]
        elif invalid == "noise_shifted":
            config.model.config.matchers[0]["representor"]["noise_flow_shift"] = 5
        else:
            key = "pair_feature_noise" if invalid == "unpaired" else "tracker_pretrained_dit"
            OmegaConf.update(config.model.config, key, False, force_add=True)
        monkeypatch.setattr(recipe, "make_config", lambda: config)
    monkeypatch.setattr(module, "parse_args", lambda: args)
    def unexpected_init(*_args):
        raise AssertionError("invalid sampling recipe reached distributed initialization")
    init_name = "initialize_parallel" if entry == "sample_checkpoint" else "_initialize_parallel"
    monkeypatch.setattr(module, init_name, unexpected_init)
    with pytest.raises(ValueError):
        module.main()


def test_vbench_trusted_frozen_config_retains_its_model_and_full_checkpoint(monkeypatch, tmp_path):
    config = make_config(size="14b")
    config.freeze()
    config_path = tmp_path / "config.pkl"
    config_path.write_bytes(pickle.dumps(config))
    module, args = arguments("generate_vbench", monkeypatch, tmp_path, "--config-file", str(config_path))
    config, source = module.prepare_config(args)
    assert source == str(config_path.resolve())
    assert config.model.config.net.dim == 5120
    assert verify_config(config)["noise_range"] == [0.0, 1000.0]
    assert verify_config(config)["noise_shift"] == 1.0
    assert config.checkpoint.strict_resume


@pytest.mark.parametrize("entry", ENTRIES)
def test_sampling_clears_training_exclusions_and_scheduler_only_loading(entry, monkeypatch, tmp_path):
    module, args = arguments(entry, monkeypatch, tmp_path)
    config = make_config()
    config.checkpoint.keys_not_to_resume = ["model", "optim", "trainer"]
    config.checkpoint.only_load_scheduler_state = True
    config.freeze()
    if entry == "generate_vbench":
        args.config_file = tmp_path / "excluded-model.pkl"
        args.config_file.write_bytes(pickle.dumps(config))
    else:
        recipe = importlib.import_module(args.config_module)
        monkeypatch.setattr(recipe, "make_config", lambda: config)
    config = prepare(module, args)
    assert not config.checkpoint.keys_not_to_resume
    assert not config.checkpoint.only_load_scheduler_state
    checkpointer = VideoCheckpointer(config.checkpoint, config.job)
    assert checkpointer.keys_to_resume_during_load() == ({"model"}, str(args.checkpoint))


@pytest.mark.parametrize("entry", ENTRIES)
def test_sampling_rejects_mismatched_checkpoint_sizes_before_initialization(entry, monkeypatch, tmp_path):
    module, args = arguments(entry, monkeypatch, tmp_path)
    config = make_config()
    config.checkpoint.dcp_allow_mismatched_size = True
    monkeypatch.setattr(importlib.import_module(args.config_module), "make_config", lambda: config)
    monkeypatch.setattr(module, "parse_args", lambda: args)
    def unexpected_init(*_args):
        raise AssertionError("incompatible strict checkpoint reached distributed initialization")
    init_name = "initialize_parallel" if entry == "sample_checkpoint" else "_initialize_parallel"
    monkeypatch.setattr(module, init_name, unexpected_init)
    with pytest.raises(ValueError, match="exact checkpoint tensor sizes"):
        module.main()


@pytest.mark.parametrize("entry,source", [
    ("sample_checkpoint", "module"),
    ("generate_vbench", "module"),
    ("generate_vbench", "pickle"),
])
@pytest.mark.parametrize("stages", [2, 3])
def test_retained_inference_rejects_pipeline_config_without_legacy_conversion(
    entry, source, stages, monkeypatch, tmp_path,
):
    module, args = arguments(entry, monkeypatch, tmp_path)
    config = make_config()
    config.model.config.decoder_pipeline_stages = stages
    shape = (1, 16, 21, 60, 104)
    config.model.config.decoder_pipeline_input_shape = shape
    if source == "pickle":
        config.freeze()
        args.config_file = tmp_path / "legacy-pipeline.pkl"
        args.config_file.write_bytes(pickle.dumps(config))
    else:
        monkeypatch.setattr(importlib.import_module(args.config_module), "make_config", lambda: config)
    monkeypatch.setattr(module, "parse_args", lambda: args)
    monkeypatch.setenv("WORLD_SIZE", "4")
    def unexpected_init(*_args):
        raise AssertionError("excluded NextGAN2 decoder reached distributed initialization")
    init_name = "initialize_parallel" if entry == "sample_checkpoint" else "_initialize_parallel"
    monkeypatch.setattr(module, init_name, unexpected_init)
    with pytest.raises(ValueError, match="single-stage decoder"):
        module.main()
    assert config.model.config.decoder_pipeline_stages == stages
    assert tuple(config.model.config.decoder_pipeline_input_shape) == shape


@pytest.mark.parametrize("stages,expected", [(2, 2), (3, 1)])
def test_other_model_keeps_decoder_and_tracker_layout_adaptation(stages, expected, monkeypatch, tmp_path):
    from method.configs.builders.logistic import make_latent_config
    module, args = arguments("generate_vbench", monkeypatch, tmp_path)
    config = make_latent_config()
    config.model.config.decoder_pipeline_stages = stages
    config.model.config.decoder_pipeline_input_shape = (1, 16, 9, 60, 104)
    config.model.config.tracker_context_parallel_size = 8
    monkeypatch.setattr(importlib.import_module(args.config_module), "make_config", lambda: config)
    prepared = prepare(module, args)
    assert prepared.model.config.tracker_context_parallel_size == args.context_parallel_size
    assert prepared.model.config.decoder_pipeline_stages == expected
    shape = prepared.model.config.decoder_pipeline_input_shape
    assert (tuple(shape) if shape is not None else None) == ((1, 16, 21, 60, 104) if expected > 1 else None)


def test_string_model_target_keeps_full_feature_checkpoint(tmp_path):
    config = make_config()
    target = config.model._target_
    config.model._target_ = f"{target.__module__}.{target.__qualname__}"
    assert prepare_checkpoint_inference(config, tmp_path, num_frames=81)
    assert config.checkpoint.strict_resume and config.model.config.matchers


def test_other_video_methods_keep_optional_matchers_but_always_load_model(tmp_path):
    from method.configs.builders.tbsm import make_latent_dit_config
    for retain in (False, True):
        config = make_latent_dit_config()
        config.checkpoint.keys_not_to_resume = ["model"]
        config.checkpoint.only_load_scheduler_state = True
        assert not prepare_checkpoint_inference(config, tmp_path, num_frames=33, retain_matchers=retain)
        assert bool(config.model.config.matchers) == retain
        assert config.checkpoint.strict_resume
        assert config.checkpoint.keys_not_to_resume == []
        assert not config.checkpoint.only_load_scheduler_state
        checkpointer = VideoCheckpointer(config.checkpoint, config.job)
        keys, path = checkpointer.keys_to_resume_during_load()
        assert keys == {"model"} and path == str(tmp_path)


@pytest.mark.parametrize("entry", ENTRIES)
def test_inference_rejects_world_size_before_parallel_initialization(entry, monkeypatch, tmp_path):
    module, args = arguments(entry, monkeypatch, tmp_path)
    monkeypatch.setattr(module, "parse_args", lambda: args)
    monkeypatch.setenv("WORLD_SIZE", "2")
    def unexpected_init(*_args):
        raise AssertionError("invalid layout reached distributed initialization")
    init_name = "initialize_parallel" if entry == "sample_checkpoint" else "_initialize_parallel"
    monkeypatch.setattr(module, init_name, unexpected_init)
    with pytest.raises(ValueError, match="Total GPUs"):
        module.main()


@pytest.mark.parametrize("flag", ["--num-samples", "--limit"])
def test_vbench_rejects_empty_generation_requests(flag, monkeypatch, tmp_path):
    module, args = arguments("generate_vbench", monkeypatch, tmp_path, flag, "0")
    monkeypatch.setattr(module, "parse_args", lambda: args)
    with pytest.raises(ValueError, match="must be positive"):
        module.main()
