"""Current representation interfaces reject unknown keys before GPU setup."""

import copy
import importlib
import pickle
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from scripts.preflight import prepare_checkpoint_inference, verify_training_recipe

RECIPES = (
    "method.configs.experiments.nextgan2.wan21_1p3b",
    "method.configs.experiments.nextgan.wan21_1p3b_latent_dit",
    "method.configs.experiments.logistic.wan21_1p3b_latent_dit",
    "method.configs.experiments.tbsm.wan21_1p3b_latent_dit",
)


def _fields(cfg):
    return cfg.model.config.get("discriminators", cfg.model.config.get("matchers"))


def _options(cfg, location):
    field = _fields(cfg)[-1]
    return {
        "model": cfg.model.config,
        "net": cfg.model.config.net,
        "field": field,
        "representor": field.representor,
        "tracker": field.tracker,
        "params": field.params,
    }[location]


@pytest.mark.parametrize("module", RECIPES)
@pytest.mark.parametrize("location", ["model", "net", "field", "representor", "tracker", "params"])
def test_force_added_unknown_keys_fail_training_and_sampling(module, location, tmp_path):
    cfg = importlib.import_module(module).make_config()
    OmegaConf.update(_options(cfg, location), "unused_legacy_option", False, force_add=True)
    expected = copy.deepcopy(cfg)
    for validate in (
        lambda: verify_training_recipe(cfg, world_size=8),
        lambda: prepare_checkpoint_inference(cfg, tmp_path, num_frames=81),
    ):
        with pytest.raises(ValueError, match="Unsupported.*unused_legacy_option"):
            validate()
        assert cfg == expected


@pytest.mark.parametrize("module", RECIPES)
@pytest.mark.parametrize(
    "option", ["parallel_real_fake_represent", "compact_tracker_text", "skip_cp_input_broadcast"]
)
def test_removed_model_switches_are_rejected_even_when_false(module, option):
    cfg = importlib.import_module(module).make_config()
    OmegaConf.update(cfg.model.config, option, False, force_add=True)
    with pytest.raises(ValueError, match=f"Unsupported model options.*{option}"):
        verify_training_recipe(cfg, world_size=8)


@pytest.mark.parametrize("module", RECIPES)
def test_tracker_constructor_controls_allowed_keys_including_removed_false_option(module):
    cfg = importlib.import_module(module).make_config()
    _fields(cfg)[-1].tracker.use_potential_grad = False
    with pytest.raises(ValueError, match="Unsupported.*tracker.*use_potential_grad"):
        verify_training_recipe(cfg, world_size=8)


@pytest.mark.parametrize("option,location", [
    ("text_dim", "tracker"), ("feat_dim", "tracker"),
    ("force_math_attention", "tracker"), ("energy_reduction", "tracker"),
    ("force_math_attention", "params"),
])
def test_factory_owned_energy_tracker_arguments_are_not_recipe_selectors(option, location):
    cfg = importlib.import_module(RECIPES[2]).make_config()
    _options(cfg, location)[option] = 1
    with pytest.raises(ValueError, match=f"Unsupported.*{option}"):
        verify_training_recipe(cfg, world_size=8)


@pytest.mark.parametrize("method", ["logistic", "tbsm"])
def test_video_encoders_do_not_accept_latent_noise_options(method):
    module = f"method.configs.experiments.{method}.wan21_1p3b_internvideo_next_dinov3"
    cfg = importlib.import_module(module).make_config()
    _fields(cfg)[-1].representor.noise_flow_shift = 1.0
    with pytest.raises(ValueError, match="Unsupported.*representor.*noise_flow_shift"):
        verify_training_recipe(cfg, world_size=8)


def _args(tmp_path, module, *, config_file=None):
    return SimpleNamespace(
        config_module=module, config_file=config_file,
        checkpoint=tmp_path / "checkpoint", num_frames=81,
        context_parallel_size=1, fsdp_shard_size=1, guidance_scale=1.0,
        unconditional_embedding_path=None, strict_checkpoint=False,
        retain_matchers=False, sigma_max=None, steps=4,
    )


@pytest.mark.parametrize("module", RECIPES)
def test_current_configs_and_frozen_pickles_pass_shared_sampler_policy(module, tmp_path):
    recipe = importlib.import_module(module)
    cfg = recipe.make_config()
    expected = copy.deepcopy(cfg)
    verify_training_recipe(cfg, world_size=8)
    assert cfg == expected
    for entry in ("sample_checkpoint", "sample_gan_checkpoint", "generate_vbench"):
        sampler = importlib.import_module("scripts." + entry)
        args = _args(tmp_path, module)
        prepared = sampler.prepare_config(args)[0] if entry == "generate_vbench" else sampler.prepare_config(args, [1, 2, 4])
        verify_training_recipe(prepared, world_size=8)
        assert prepared.checkpoint.strict_resume and not prepared.checkpoint.load_training_state
    cfg.freeze()
    config_file = tmp_path / "config.pkl"
    config_file.write_bytes(pickle.dumps(cfg, protocol=4))
    sampler = importlib.import_module("scripts.generate_vbench")
    prepared, source = sampler.prepare_config(_args(tmp_path, module, config_file=config_file))
    verify_training_recipe(prepared, world_size=8)
    assert source == str(config_file.resolve())
    assert prepared.checkpoint.strict_resume and not prepared.checkpoint.load_training_state


def test_unknown_frozen_field_options_fail_before_vbench_drops_training_fields(tmp_path):
    cfg = importlib.import_module(RECIPES[-1]).make_config()
    _fields(cfg)[-1].tracker.unused_legacy_option = False
    cfg.freeze()
    config_file = tmp_path / "config.pkl"
    config_file.write_bytes(pickle.dumps(cfg, protocol=4))
    sampler = importlib.import_module("scripts.generate_vbench")
    with pytest.raises(ValueError, match="Unsupported.*tracker.*unused_legacy_option"):
        sampler.prepare_config(_args(tmp_path, RECIPES[-1], config_file=config_file))


@pytest.mark.parametrize("module", RECIPES)
@pytest.mark.parametrize("option,value", [
    ("noise_timestep_range", [0.0, 1000.0]),
    ("noise_timestep_range", [0.0, 500.0]),
    ("noise_flow_shift", 1.0),
    ("noise_flow_shift", 5.0),
])
@pytest.mark.parametrize("entry", [
    "training", "sample_checkpoint", "sample_gan_checkpoint", "generate_vbench", "frozen_vbench",
])
def test_removed_noise_keys_fail_before_training_sampling_or_field_removal(
    module, option, value, entry, monkeypatch, tmp_path,
):
    recipe = importlib.import_module(module)
    cfg = recipe.make_config()
    _fields(cfg)[-1].representor[option] = value
    monkeypatch.setattr(recipe, "make_config", lambda: cfg)
    with pytest.raises(ValueError, match=f"Unsupported.*representor.*{option}"):
        if entry == "training":
            from scripts import train

            monkeypatch.setenv("WORLD_SIZE", "8")

            def unexpected_init():
                raise AssertionError("removed noise key reached distributed initialization")

            monkeypatch.setattr(train.distributed, "init", unexpected_init)
            train.launch(cfg, SimpleNamespace())
        else:
            config_file = None
            if entry == "frozen_vbench":
                cfg.freeze()
                config_file = tmp_path / "config.pkl"
                config_file.write_bytes(pickle.dumps(cfg, protocol=4))
                entry = "generate_vbench"
            sampler = importlib.import_module("scripts." + entry)
            args = _args(tmp_path, module, config_file=config_file)
            if entry == "generate_vbench":
                sampler.prepare_config(args)
            else:
                sampler.prepare_config(args, [1, 2, 4])
    assert option in _fields(cfg)[-1].representor


@pytest.mark.parametrize("module", RECIPES)
@pytest.mark.parametrize("layers", [[], [7, 11], [11, 11]])
def test_every_latent_field_requires_one_layer_before_training_or_inference(module, layers, tmp_path):
    cfg = importlib.import_module(module).make_config()
    _fields(cfg)[-1].representor.layers = layers
    for validate in (
        lambda: verify_training_recipe(cfg, world_size=8),
        lambda: prepare_checkpoint_inference(cfg, tmp_path, num_frames=81),
    ):
        with pytest.raises(ValueError, match="layers"):
            validate()


@pytest.mark.parametrize("module", RECIPES)
@pytest.mark.parametrize("size", ["1p3b", "14b"])
@pytest.mark.parametrize("damage", ["single_layer", "reordered_layers", "wrong_pool"])
@pytest.mark.parametrize("entry", ["training", "sample_checkpoint", "sample_gan_checkpoint", "frozen_vbench"])
def test_old_latent_topologies_fail_before_training_or_sampling(
    module, size, damage, entry, monkeypatch, tmp_path,
):
    module = module.replace("1p3b", size)
    recipe = importlib.import_module(module)
    cfg = recipe.make_config()
    if damage == "single_layer":
        key = "discriminators" if "discriminators" in cfg.model.config else "matchers"
        cfg.model.config[key] = [_fields(cfg)[1]]
    elif damage == "reordered_layers":
        _fields(cfg)[0].representor.layers = [15]
        _fields(cfg)[2].representor.layers = [7]
    else:
        cfg.model.config.latent_feature_spatial_pool = [2, 2] if size == "1p3b" else [1, 1]
    monkeypatch.setattr(recipe, "make_config", lambda: cfg)
    with pytest.raises(ValueError, match="Latent-DiT"):
        if entry == "training":
            from scripts import train

            monkeypatch.setenv("WORLD_SIZE", "8")
            monkeypatch.setattr(train.distributed, "init", lambda: pytest.fail("GPU init reached"))
            train.launch(cfg, SimpleNamespace())
        else:
            config_file = None
            if entry == "frozen_vbench":
                cfg.freeze()
                config_file = tmp_path / "old-config.pkl"
                config_file.write_bytes(pickle.dumps(cfg, protocol=4))
                entry = "generate_vbench"
            args = _args(tmp_path, module, config_file=config_file)
            sampler = importlib.import_module("scripts." + entry)
            if entry == "generate_vbench":
                sampler.prepare_config(args)
            else:
                sampler.prepare_config(args, [1, 2, 4])


@pytest.mark.parametrize("module", RECIPES)
@pytest.mark.parametrize("size", ["1p3b", "14b"])
def test_current_three_field_frozen_config_keeps_pooling_for_sampling(module, size, tmp_path):
    from scripts import generate_vbench

    module = module.replace("1p3b", size)
    cfg = importlib.import_module(module).make_config()
    cfg.freeze()
    config_file = tmp_path / "current-config.pkl"
    config_file.write_bytes(pickle.dumps(cfg, protocol=4))
    config, source = generate_vbench.prepare_config(_args(tmp_path, module, config_file=config_file))
    assert source == str(config_file.resolve())
    assert tuple(config.model.config.latent_feature_spatial_pool) == ((1, 1) if size == "1p3b" else (2, 2))
    fields = _fields(config)
    if ".tbsm." in module:
        assert not fields  # TBSM model-only inference deliberately omits training matchers.
    else:
        assert [tuple(field.representor.layers) for field in fields] == [(7,), (11,), (15,)]
    assert config.checkpoint.strict_resume and not config.checkpoint.load_training_state
