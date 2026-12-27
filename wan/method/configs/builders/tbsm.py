"""TBSM construction for both Wan2.1 sizes and the retained F81 variants."""

from __future__ import annotations

from copy import deepcopy

from method.configs.builders.common import (
    make_training_config,
    make_videomae_representor,
    make_wan21_components,
)
from method.configs.builders.representors import (
    make_dinov3_vjepa2_videomaev2_discriminators,
    make_internvideo_next_dinov3_discriminators,
)
from method.configs.defaults.optimizer import AdamWConfig
from method.configs.pretrained_paths import WAN_250K_DATASET_ROOT
from method.data.full81 import create_full81_dataloader
from method.models.tbsm import TBSMVideoConfig, TBSMVideoModel
from third_party.imaginaire import config as imaginaire_config
from third_party.imaginaire.lazy_config import LazyCall as L
from third_party.imaginaire.lazy_config import LazyDict

_FIXED_PROMPT = (
    "A golden retriever runs across a grassy field in bright natural sunlight, "
    "tail wagging, tongue out, cinematic lighting."
)


def make_config(
    *,
    size: str = "1p3b",
    decoder_pipeline_stages: int = 1,
    decoder_pipeline_temporal_chunk_size: int = 0,
    decoder_pipeline_input_shape: tuple[int, int, int, int, int] | None = None,
) -> imaginaire_config.Config:
    model_config = TBSMVideoConfig(
        **make_wan21_components(size=size),
        fsdp_shard_size=8,
        decoder_pipeline_stages=decoder_pipeline_stages,
        decoder_pipeline_temporal_chunk_size=decoder_pipeline_temporal_chunk_size,
        decoder_pipeline_input_shape=decoder_pipeline_input_shape,
        matchers=[
            {
                "representor": make_videomae_representor(),
                "tracker": {
                    "hidden_dim": 768,
                    "depth": 4,
                    "num_heads": 12,
                    "compute_dtype": "bf16",
                },
                "params": {"intra_weight": 0.9, "track_weight": 0.9},
            }
        ],
    )
    cfg = make_training_config(
        model=L(TBSMVideoModel)(config=model_config, _recursive_=False),
        optimizer=AdamWConfig,
        project="tbsm_video_rcm",
        name="tbsm_lora_r256_cfg1" if size == "1p3b" else f"tbsm-{size}-lora-r256-cfg1",
        sample_output_subdir="tbsm_samples",
    )
    cfg.job.group = f"wan21_{size}"
    if cfg.model_parallel is not None:
        cfg.model_parallel.context_parallel_size = 1
    return cfg


def make_videomae_config(*, size: str = "1p3b"):
    """F81 TBSM using the frozen VideoMAE encoder."""
    cfg = make_config(size=size)
    dataset = f"{WAN_250K_DATASET_ROOT}/shard-*.tar"
    cfg.dataloader_train.num_workers = 2
    cfg.dataloader_train.exclude_path_patterns = []
    cfg.dataloader_train.tar_path_pattern = dataset
    cfg.dataloader_val.tar_path_pattern = dataset
    cfg.job.project = "video_rcm"
    cfg.job.name = f"tbsm-{size}-f81-videomae"
    cfg.trainer.callbacks.qualitative_sample.every_n = 250
    cfg.trainer.run_validation = False
    cfg.trainer.timeout_period = 3600
    cfg.model_parallel.context_parallel_size = 4
    cfg.checkpoint.save_iter = 250
    return cfg


def _latent_fields(feat_dim: int):
    fields = []
    for layer in (7, 11, 15):
        params = {"intra_weight": 0.0, "track_weight": 1.0}
        fields.append(
            LazyDict(
                {
                    "representor": LazyDict(
                        {
                            "type": "latent_dit",
                            "layers": [layer],
                            "feat_dim": feat_dim,
                        },
                        flags={"allow_objects": True},
                    ),
                    "tracker": LazyDict(
                        {
                            "hidden_dim": 768,
                            "depth": 4,
                            "num_heads": 12,
                            "compute_dtype": "bf16",
                            "context_parallel_backend": "ring",
                            "ring_math_attention": True,
                            "ring_math_query_chunk_size": 8192,
                            "activation_checkpoint": True,
                            "checkpoint_query_chunks": True,
                        },
                        flags={"allow_objects": True},
                    ),
                    "params": LazyDict(params, flags={"allow_objects": True}),
                },
                flags={"allow_objects": True},
            )
        )
    return fields


def _configure_latent_fields(cfg, *, size):
    model = cfg.model.config
    model.net.sac_config.mode = "none"
    model.net.context_parallel_backend = "ring"
    model.matchers = _latent_fields(model.net.dim)
    model.tracker_lr = 1e-05
    model.latent_feature_spatial_pool = [1, 1] if size == "1p3b" else [2, 2]
    cfg.optimizer.lr = 2e-06
    cfg.trainer.callbacks.qualitative_sample.fixed_prompt = _FIXED_PROMPT
    cfg.trainer.run_validation = False


def make_latent_dit_config(*, size: str = "1p3b"):
    """Three noisy latent-DiT fields without reference repulsion."""
    cfg = make_config(size=size)
    _configure_latent_fields(cfg, size=size)
    dataset = f"{WAN_250K_DATASET_ROOT}/shard-*.tar"
    cfg.dataloader_train.num_workers = 2
    cfg.dataloader_train.shuffle_buffer = 128
    cfg.dataloader_train.exclude_path_patterns = []
    cfg.dataloader_train.tar_path_pattern = dataset
    cfg.dataloader_train._target_ = create_full81_dataloader
    cfg.dataloader_val.shuffle_buffer = 4
    cfg.dataloader_val.tar_path_pattern = dataset
    cfg.dataloader_val._target_ = create_full81_dataloader
    cfg.job.name = f"tbsm-{size}-f81-layers7-11-15-pool{1 if size == '1p3b' else 2}"
    cfg.trainer.grad_accum_iter = 32
    cfg.model_parallel.context_parallel_size = 8
    return cfg


def _external_matchers(cfg, combination: str):
    factories = {
        "internvideo_next_dinov3": make_internvideo_next_dinov3_discriminators,
        "dinov3_vjepa2_videomaev2": make_dinov3_vjepa2_videomaev2_discriminators,
    }
    if combination not in factories:
        raise ValueError(f"Unknown TBSM encoder combination: {combination}")
    template = cfg.model.config.matchers[0]
    # Share encoder specifications with other methods, retaining TBSM's own
    # vector tracker and scattering parameters for every independent field.
    cfg.model.config.matchers = [
        LazyDict(
            {
                "representor": deepcopy(spec["representor"]),
                "tracker": deepcopy(template["tracker"]),
                "params": deepcopy(template["params"]),
            },
            flags={"allow_objects": True},
        )
        for spec in factories[combination]()
    ]
    # External encoders consume decoded clean latents. Only latent-DiT fields
    # use paired feature noise; these video fields take the ordinary VAE path.
    return cfg


def make_encoder_combination_config(*, combination: str):
    """1.3B TBSM encoder ensemble with the VideoMAE baseline's scattering."""
    cfg = _external_matchers(make_videomae_config(), combination)
    cfg.job.name = f"tbsm-1p3b-f81-{combination}"
    return cfg
