"""Shared NextGAN / Logistic GAN configuration construction.

Both methods use GANVideoModel and its discriminator schema. No TBSM model or
experiment recipe is needed to construct their Wan components and runtime.
"""

from third_party.imaginaire.lazy_config import LazyCall as L
from megatron.core import ModelParallelConfig
from method.configs.builders.common import (
    make_training_config,
    make_videomae_representor,
    make_wan21_components,
)
from method.configs.defaults.optimizer import AdamWConfig, FusedAdamWConfig
from method.configs.pretrained_paths import WAN_NEGATIVE_EMBEDDING, WAN_250K_DATASET_ROOT
from method.models.nextgan import GANVideoConfig, GANVideoModel


def make_adversarial_config(
    *,
    loss_mode: str,
    job_name: str,
    size: str = "1p3b",
    tracker_context_parallel: bool = False,
    critic_steps: int = 2,
    context_parallel_size: int = 2,
    fsdp_shard_size: int = 4,
    decoder_pipeline_stages: int = 1,
    decoder_pipeline_temporal_chunk_size: int = 0,
    decoder_pipeline_input_shape: tuple[int, int, int, int, int] | None = None,
    decoder_pipeline_cuts: tuple[int, ...] | None = None,
    representor_compute_dtype: str = "bf16",
):
    if context_parallel_size < 1:
        raise ValueError("context_parallel_size must be positive")
    if fsdp_shard_size < 1:
        raise ValueError("fsdp_shard_size must be positive")
    if isinstance(critic_steps, bool) or not isinstance(critic_steps, int) or critic_steps < 1:
        raise ValueError("critic_steps must be a positive integer")
    representor = make_videomae_representor()
    representor["compute_dtype"] = representor_compute_dtype
    discriminator = dict(
        representor=representor,
        tracker=dict(
            hidden_dim=768,
            depth=4,
            num_heads=12,
            compute_dtype="bf16",
            context_parallel_backend="ring",
            ring_math_attention=True,
        ),
        params=dict(loss_weight=1.0),
    )
    model_config = GANVideoConfig(
        **make_wan21_components(size=size),
        discriminators=[discriminator],
        unconditional_embedding_path=str(WAN_NEGATIVE_EMBEDDING),
        guidance_scale=1.0,
        precision="bfloat16",
        fsdp_shard_size=fsdp_shard_size,
        input_latents_normalized=True,
        decoder_pipeline_stages=decoder_pipeline_stages,
        decoder_pipeline_temporal_chunk_size=decoder_pipeline_temporal_chunk_size,
        decoder_pipeline_input_shape=decoder_pipeline_input_shape,
        decoder_pipeline_cuts=decoder_pipeline_cuts,
        loss_mode=loss_mode,
        generator_ema_beta=0.999 if loss_mode == "nextgan" else None,
        # Logistic reduces global energy before softplus; NextGAN uses the
        # additive energy path. Both preserve the configured CP topology.
        tracker_context_parallel=tracker_context_parallel,
        critic_steps=critic_steps,
        max_simulation_steps=4,
        discriminator_lr=5.0e-5,
        discriminator_weight_decay=0.0,
        discriminator_betas=(0.0, 0.99),
    )
    cfg = make_training_config(
        model=L(GANVideoModel)(config=model_config, _recursive_=False),
        optimizer=FusedAdamWConfig if size == "1p3b" else AdamWConfig,
        project="gan_video_rcm",
        name=job_name,
        sample_output_subdir="gan_samples",
    )
    # Preserve the GAN fallback for import orders in which Imaginaire probes
    # Megatron before ModelParallelConfig has finished importing.
    if cfg.model_parallel is None:
        cfg.model_parallel = ModelParallelConfig()
    cfg.model_parallel.context_parallel_size = context_parallel_size
    cfg.job.group = f"wan21_{size}"
    # K D updates followed by one G update, each using fresh microbatches.
    cfg.trainer.grad_accum_iter = 1
    return cfg


def make_streaming_adversarial_config(
    *, loss_mode: str, job_name: str, size: str = "1p3b",
    dataset_root: str = WAN_250K_DATASET_ROOT,
):
    """Shared F81 decoder-streaming setup with the original full data split."""
    cfg = make_adversarial_config(
        loss_mode=loss_mode,
        job_name=job_name,
        size=size,
        context_parallel_size=4 if size == "1p3b" else 8,
        fsdp_shard_size=2 if size == "1p3b" else 8,
        tracker_context_parallel=True,
        critic_steps=2,
        decoder_pipeline_stages=4,
        decoder_pipeline_temporal_chunk_size=1,
        decoder_pipeline_input_shape=(1, 16, 21, 60, 104),
        decoder_pipeline_cuts=(13, 16, 18),
    )
    if size == "14b":
        # Video feature lengths need not divide Wan CP8; use two CP4 tracker
        # groups within each Wan group, as in the retained 14B decoder route.
        cfg.model.config.tracker_context_parallel_size = 4
    cfg.dataloader_train.tar_path_pattern = f"{dataset_root}/shard-*.tar"
    cfg.dataloader_train.exclude_path_patterns = ()
    cfg.dataloader_train.num_workers = 2
    cfg.dataloader_val.tar_path_pattern = f"{dataset_root}/shard-*.tar"
    cfg.dataloader_val.exclude_path_patterns = ()
    cfg.trainer.run_validation = False
    cfg.trainer.timeout_period = 3600
    cfg.trainer.callbacks.qualitative_sample.run_at_start = False
    # Avoid changing the reference sample according to restart timing.
    cfg.trainer.callbacks.qualitative_sample.run_on_resume = False
    return cfg
