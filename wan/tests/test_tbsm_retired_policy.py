"""Reject removed TBSM options before inference can discard training fields."""

import copy
import importlib
import pickle
from types import SimpleNamespace

import pytest

from scripts.preflight import verify_training_recipe

LATENT_RECIPE = "method.configs.experiments.tbsm.wan21_1p3b_latent_dit"
ENTRY_MODES = (
    ("sample_checkpoint", False),
    ("sample_gan_checkpoint", False),
    ("generate_vbench", False),
    ("generate_vbench", True),
)
RETIRED_DEFAULTS = (("generator_tracker_query", "interpolation"), ("normalize_v", None))


def _args(tmp_path, module=LATENT_RECIPE, *, retain=False, config_file=None):
    return SimpleNamespace(
        config_module=module, config_file=config_file,
        checkpoint=tmp_path / "checkpoint", num_frames=81,
        context_parallel_size=1, fsdp_shard_size=1, guidance_scale=1.0,
        unconditional_embedding_path=None, strict_checkpoint=False,
        retain_matchers=retain, sigma_max=None, steps=4,
    )


def _prepare(entry, args):
    sampler = importlib.import_module("scripts." + entry)
    if entry == "generate_vbench":
        return sampler.prepare_config(args)[0]
    return sampler.prepare_config(args, [1, 2, 4])


@pytest.mark.parametrize(
    "option,value,index",
    [
        ("generator_tracker_query", "interpolation", 0),
        ("generator_tracker_query", "projectile", 2),
        ("normalize_v", None, 1),
        ("normalize_v", False, 2),
        ("normalize_v", True, 0),
    ],
)
def test_training_preflight_rejects_retired_keys_in_every_matcher(option, value, index):
    cfg = importlib.import_module(LATENT_RECIPE).make_config()
    cfg.model.config.matchers[index].params[option] = value
    with pytest.raises(ValueError, match=f"Unsupported.*params.*{option}"):
        verify_training_recipe(cfg, world_size=8)


@pytest.mark.parametrize("entry,retain", ENTRY_MODES)
@pytest.mark.parametrize("option,value", RETIRED_DEFAULTS)
def test_sampler_rejects_retired_defaults_before_dropping_matchers(
    entry, retain, option, value, monkeypatch, tmp_path,
):
    recipe = importlib.import_module(LATENT_RECIPE)
    cfg = recipe.make_config()
    cfg.model.config.matchers[-1].params[option] = value
    monkeypatch.setattr(recipe, "make_config", lambda: cfg)
    with pytest.raises(ValueError, match=f"Unsupported.*params.*{option}"):
        _prepare(entry, _args(tmp_path, retain=retain))
    assert len(cfg.model.config.matchers) == 3
    assert option in cfg.model.config.matchers[-1].params


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("option,value", RETIRED_DEFAULTS)
def test_vbench_rejects_retired_keys_from_a_real_frozen_pickle(
    retain, option, value, tmp_path,
):
    cfg = importlib.import_module(LATENT_RECIPE).make_config()
    cfg.model.config.matchers[-1].params[option] = value
    cfg.freeze()
    config_file = tmp_path / "config.pkl"
    config_file.write_bytes(pickle.dumps(cfg, protocol=4))
    with pytest.raises(ValueError, match=f"Unsupported.*params.*{option}"):
        _prepare("generate_vbench", _args(tmp_path, retain=retain, config_file=config_file))


@pytest.mark.parametrize(
    "variant", ["latent_dit", "internvideo_next_dinov3", "dinov3_vjepa2_videomaev2"]
)
def test_current_tbsm_routes_pass_training_and_all_sampler_modes(
    variant, monkeypatch, tmp_path,
):
    module = "method.configs.experiments.tbsm.wan21_1p3b_" + variant
    recipe = importlib.import_module(module)
    cfg = recipe.make_config()
    verify_training_recipe(cfg, world_size=8)
    fields = copy.deepcopy(cfg.model.config.matchers)
    monkeypatch.setattr(recipe, "make_config", lambda: copy.deepcopy(cfg))
    for entry, retain in ENTRY_MODES:
        prepared = _prepare(entry, _args(tmp_path, module, retain=retain))
        verify_training_recipe(prepared, world_size=8)
        assert prepared.model.config.matchers == (fields if retain else [])
        assert prepared.checkpoint.strict_resume
        assert not prepared.checkpoint.load_training_state

    cfg.freeze()
    config_file = tmp_path / "config.pkl"
    config_file.write_bytes(pickle.dumps(cfg, protocol=4))
    prepared = _prepare("generate_vbench", _args(tmp_path, module, config_file=config_file))
    verify_training_recipe(prepared, world_size=8)
    assert not prepared.model.config.matchers
    assert prepared.checkpoint.strict_resume and not prepared.checkpoint.load_training_state
