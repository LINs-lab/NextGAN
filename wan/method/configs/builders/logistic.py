"""Shared Logistic GAN construction and paired noisy latent-DiT experiments.

Named experiments select a representor and resource layout on top of this
builder. NextGAN selects its own objective through the shared implementation."""

from __future__ import annotations

from third_party.imaginaire.lazy_config import LazyDict
from method.configs.builders.adversarial import (
    make_adversarial_config,
    make_streaming_adversarial_config,
)


def make_config(
    *,
    tracker_context_parallel: bool = False,
    critic_steps: int = 2,
    context_parallel_size: int = 2,
    fsdp_shard_size: int = 4,
    decoder_pipeline_stages: int = 1,
    decoder_pipeline_temporal_chunk_size: int = 0,
    decoder_pipeline_input_shape: tuple[int, int, int, int, int] | None = None,
    decoder_pipeline_cuts: tuple[int, ...] | None = None,
    representor_compute_dtype: str = "bf16",
    job_name: str = "wan21_1p3b_logistic-adversarial",
):
    return make_adversarial_config(
        loss_mode="logistic",
        tracker_context_parallel=tracker_context_parallel,
        critic_steps=critic_steps,
        context_parallel_size=context_parallel_size,
        fsdp_shard_size=fsdp_shard_size,
        decoder_pipeline_stages=decoder_pipeline_stages,
        decoder_pipeline_temporal_chunk_size=decoder_pipeline_temporal_chunk_size,
        decoder_pipeline_input_shape=decoder_pipeline_input_shape,
        decoder_pipeline_cuts=decoder_pipeline_cuts,
        representor_compute_dtype=representor_compute_dtype,
        job_name=job_name,
    )


def make_latent_config(*, size="1p3b"):
    """Three-field Logistic GAN using shared noisy latent inputs and times."""
    cfg = make_streaming_adversarial_config(
        loss_mode="logistic",
        size=size,
        job_name=f"logistic-{size}-f81-layers7-11-15-pool{1 if size == '1p3b' else 2}",
    )
    model = cfg.model.config
    model.net.sac_config.mode = "none"
    cp = 4 if size == "1p3b" else 8
    if size == "14b":
        model.net.context_parallel_backend = "ring"
    model.discriminators = [
        LazyDict(
            {
                "representor": LazyDict(
                    {
                        "type": "latent_dit",
                        "layers": [layer],
                        "feat_dim": model.net.dim,
                    },
                    flags={"allow_objects": True},
                ),
                "tracker": LazyDict(
                    {
                        "hidden_dim": 768,
                        "depth": 4,
                        "num_heads": 12,
                        "compute_dtype": "bf16",
                        # Latent fields share Wan's CP group. Ring attention
                        # supports CP8 without dividing the tracker's 12 heads.
                        "context_parallel_backend": "ulysses" if size == "1p3b" else "ring",
                        "ring_math_attention": True,
                        "ring_math_query_chunk_size": 8192,
                        "activation_checkpoint": True,
                        "checkpoint_query_chunks": True,
                    },
                    flags={"allow_objects": True},
                ),
                "params": LazyDict({"loss_weight": 1.0}, flags={"allow_objects": True}),
            },
            flags={"allow_objects": True},
        )
        for layer in (7, 11, 15)
    ]
    model.latent_feature_spatial_pool = [1, 1] if size == "1p3b" else [2, 2]
    model.fsdp_shard_size = cp
    model.tracker_context_parallel_size = cp
    model.decoder_pipeline_stages = 1
    model.decoder_pipeline_temporal_chunk_size = 0
    model.decoder_pipeline_cuts = None
    model.decoder_pipeline_input_shape = None
    cfg.trainer.grad_accum_iter = 2
    return cfg
