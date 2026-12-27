"""NextGAN encoder choices share a layout without depending on Logistic recipes."""

import ast
import copy
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from method.configs.builders.nextgan_video import make_combination_config
from method.configs.builders.representors import (
    make_dinov3_vjepa2_videomaev2_discriminators,
    make_internvideo_next_dinov3_discriminators,
)
from scripts.preflight import verify_training_recipe


PAIR = "internvideo_next_dinov3"
TRIPLE = "dinov3_vjepa2_videomaev2"
PUBLIC_PAIR = "method.configs.experiments.nextgan.wan21_1p3b_" + PAIR


def test_pair_only_changes_representation_and_run_name():
    triple = make_combination_config(size="1p3b")
    pair = importlib.import_module(PUBLIC_PAIR).make_config()
    assert pair.model.config.loss_mode == "nextgan"
    assert pair.model.config.discriminators == make_internvideo_next_dinov3_discriminators()
    assert pair.job.name == "nextgan_wan21_1p3b_internvideo_next_dinov3"
    verify_training_recipe(pair, world_size=24)
    pair.model.config.discriminators = copy.deepcopy(triple.model.config.discriminators)
    pair.job.name = triple.job.name
    assert pair == triple


@pytest.mark.parametrize("size", ["1p3b", "14b"])
def test_default_triple_keeps_the_existing_public_recipe(size):
    implicit = make_combination_config(size=size)
    explicit = make_combination_config(size=size, combination=TRIPLE)
    public = importlib.import_module(
        f"method.configs.experiments.nextgan.wan21_{size}_{TRIPLE}"
    ).make_config()
    assert implicit == explicit == public
    assert implicit.model.config.discriminators == make_dinov3_vjepa2_videomaev2_discriminators()
    assert implicit.job.name == (
        "nextgan_wan21_1p3b_f81_3n24g_cp8_fsdp8_three_representers-adv"
        if size == "1p3b" else "nextgan_wan21_14b_dinov3_vjepa2_videomaev2"
    )


def test_combination_builds_do_not_share_representation_or_recovery_state():
    original = make_combination_config(combination=PAIR)
    expected = copy.deepcopy(original)
    changed = make_combination_config(combination=PAIR)
    changed.model.config.discriminators[0]["tracker"]["hidden_dim"] += 8
    changed.model.config.discriminators[1]["representor"]["clip_batch_size"] = 1
    changed.checkpoint.keys_not_to_resume.append("model")
    make_combination_config(combination=TRIPLE)
    assert original == expected
    assert make_combination_config(combination=PAIR) == expected


@pytest.mark.parametrize("combination", [PAIR, TRIPLE])
def test_external_combinations_use_clean_video_representor_inputs(combination):
    cfg = make_combination_config(combination=combination)
    assert cfg.model.config.decoder_pipeline_stages == 4
    for field in cfg.model.config.discriminators:
        representor = field["representor"]
        assert representor["type"] != "latent_dit"
        assert "noise_timestep_range" not in representor
        assert "noise_flow_shift" not in representor


@pytest.mark.parametrize("entry", ["sample_checkpoint", "sample_gan_checkpoint", "generate_vbench"])
def test_pair_prepares_for_checkpoint_sampling(entry, tmp_path):
    args = SimpleNamespace(
        config_module=PUBLIC_PAIR, config_file=None,
        checkpoint=tmp_path / "checkpoint", num_frames=81,
        context_parallel_size=4, fsdp_shard_size=4, guidance_scale=1.0,
        unconditional_embedding_path=None, strict_checkpoint=False,
        retain_matchers=False, sigma_max=None, steps=4,
    )
    sampler = importlib.import_module("scripts." + entry)
    cfg = (sampler.prepare_config(args)[0] if entry == "generate_vbench"
           else sampler.prepare_config(args, [1, 2, 4]))
    verify_training_recipe(cfg, world_size=4)
    assert cfg.model.config.loss_mode == "nextgan"
    assert [field["representor"]["type"] for field in cfg.model.config.discriminators] == [
        "internvideo_next", "dinov3",
    ]
    from method.checkpointing.distributed import VideoCheckpointer

    keys, path = VideoCheckpointer(cfg.checkpoint, cfg.job).keys_to_resume_during_load()
    assert keys == {"model"} and path == str(args.checkpoint)


def test_unknown_combination_fails_before_constructing_a_recipe():
    with pytest.raises(ValueError, match="combination"):
        make_combination_config(combination="unknown")


def test_combination_builder_does_not_import_logistic_configuration():
    path = Path(__file__).resolve().parents[1] / "method/configs/builders/nextgan_video.py"
    dependencies = [node.module for node in ast.walk(ast.parse(path.read_text()))
                    if isinstance(node, ast.ImportFrom) and node.module]
    assert not any(".logistic" in module for module in dependencies)
