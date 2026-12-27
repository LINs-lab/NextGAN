"""Both public Logistic latent recipes retain their noise and loading policies."""

import importlib
import sys
from types import SimpleNamespace

import pytest


def test_gan_sampler_defaults_to_a_retained_public_combination(monkeypatch, tmp_path):
    from scripts import sample_gan_checkpoint as sampler

    monkeypatch.setattr(sys, "argv", [
        "sample_gan_checkpoint", "--checkpoint", str(tmp_path / "checkpoint"),
        "--output-dir", str(tmp_path / "videos"), "--prompt", "test",
    ])
    args = sampler.parse_args()
    assert args.config_module == (
        "method.configs.experiments.logistic.wan21_1p3b_internvideo_next_dinov3"
    )
    cfg = sampler.prepare_config(args, [1, 2, 4])
    assert cfg.model.config.loss_mode == "logistic"
    assert [field["representor"]["type"] for field in cfg.model.config.discriminators] == [
        "internvideo_next", "dinov3",
    ]


@pytest.mark.parametrize("entry", [
    "training", "sample_checkpoint", "sample_gan_checkpoint", "generate_vbench",
])
@pytest.mark.parametrize("size,cp,dim", [("1p3b", 4, 1536), ("14b", 8, 5120)])
def test_public_logistic_latent_policy_and_inference(entry, size, cp, dim, tmp_path):
    module_name = f"method.configs.experiments.logistic.wan21_{size}_latent_dit"
    recipe = importlib.import_module(module_name)
    cfg = recipe.make_config()
    from method.models.nextgan import GANVideoModel
    from scripts.preflight import verify_training_recipe

    assert cfg.model._target_ is GANVideoModel
    assert cfg.model_parallel.context_parallel_size == cp
    assert cfg.model.config.fsdp_shard_size == cp
    assert cfg.model.config.tracker_context_parallel_size == cp
    assert cfg.model.config.net.dim == dim
    assert tuple(cfg.model.config.latent_feature_spatial_pool) == ((1, 1) if size == "1p3b" else (2, 2))
    assert cfg.model.config.decoder_pipeline_stages == 1
    assert cfg.model.config.decoder_pipeline_cuts is None
    assert cfg.model.config.decoder_pipeline_temporal_chunk_size == 0
    assert cfg.model.config.decoder_pipeline_input_shape is None
    if size == "14b":
        # Tracker width768 / heads12 cannot use Ulysses at CP8. Both trees
        # retain the ring backend while the actual Wan width is5120.
        assert cfg.model.config.net.context_parallel_backend == "ring"
        assert cfg.model.config.discriminators[0]["tracker"]["context_parallel_backend"] == "ring"
        assert cfg.optimizer.optim_type == "adamw"
    verify_training_recipe(cfg, world_size=8)
    if entry != "training":
        args = SimpleNamespace(
            config_module=module_name, config_file=None,
            checkpoint=tmp_path / "checkpoint", num_frames=81,
            context_parallel_size=cp, fsdp_shard_size=cp, guidance_scale=1.0,
            unconditional_embedding_path=None, strict_checkpoint=False,
            retain_matchers=False, sigma_max=None, steps=4,
        )
        sampler = importlib.import_module("scripts." + entry)
        prepared = (sampler.prepare_config(args)[0] if entry == "generate_vbench"
                    else sampler.prepare_config(args, [1, 2, 4]))
        verify_training_recipe(prepared, world_size=cp)
        from method.checkpointing.distributed import VideoCheckpointer

        keys, path = VideoCheckpointer(prepared.checkpoint, prepared.job).keys_to_resume_during_load()
        assert keys == {"model"} and path == str(args.checkpoint)
        assert prepared.checkpoint.strict_resume
        cfg = prepared
    assert cfg.model.config.loss_mode == "logistic"
    assert len(cfg.model.config.discriminators) == 3
    field = cfg.model.config.discriminators[0]
    assert field["representor"]["type"] == "latent_dit"
    assert field["representor"]["feat_dim"] == dim
    assert [tuple(f["representor"]["layers"]) for f in cfg.model.config.discriminators] == [(7,), (11,), (15,)]
    assert not {"noise_timestep_range", "noise_flow_shift"}.intersection(field["representor"])
    from method.representations.latent_dit import LatentDiTRepresentor

    adapter = LatentDiTRepresentor(layers=field["representor"]["layers"], feat_dim=dim)
    assert adapter.feature_input_signature == ("noisy", (0.0, 1000.0), 1.0)
