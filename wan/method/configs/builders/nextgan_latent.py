"""Shared F81 NextGAN builder using three independent latent-DiT fields.

The named latent-DiT experiment additionally selects its tracker topology."""

from __future__ import annotations

from copy import deepcopy

from method.configs.builders.nextgan_video import (
    make_config as make_base_config,
)


def make_config(*, size="1p3b"):
    cfg = make_base_config(size=size)
    # Latent DiT tokens are much denser than decoder-backed video features
    # (21*30*52 for 480x832). The builder uses CP8; named experiments
    # select their size-specific topology below.
    cfg.model_parallel.context_parallel_size = 8
    # Wan's communicator is CP8; tracker must use the same groups because the
    # latent teacher feature gather is performed inside Wan CP.  A wider
    # tracker group would cross independent CP/data replicas and deadlock.
    cfg.model.config.fsdp_shard_size = 8
    cfg.model.config.net.context_parallel_backend = "ring"
    cfg.model.config.tracker_context_parallel = True
    cfg.model.config.tracker_context_parallel_size = 8
    # Latent-DiT never decodes videos; disable the inherited decoder pipeline
    # and its extra communicators. Keep Wan selective checkpointing off.
    cfg.model.config.net.sac_config.mode = "none"
    cfg.model.config.decoder_pipeline_stages = 1
    cfg.model.config.decoder_pipeline_cuts = None
    cfg.model.config.decoder_pipeline_temporal_chunk_size = 0
    representor = cfg.model.config.discriminators[0]["representor"]
    representor.clear()
    representor.update(
        {
            "type": "latent_dit",
            "layers": (7,),
            "feat_dim": cfg.model.config.net.dim,
        }
    )
    tracker = cfg.model.config.discriminators[0]["tracker"]
    tracker.update(
        # Each field retains the decoder-backed tracker architecture.
        hidden_dim=768,
        depth=4,
        num_heads=12,
        # Match the validated latent NextGAN path: one full local query tile and
        # explicit query-chunk recomputation bound the second-order graph.
        ring_math_query_chunk_size=8192,
        activation_checkpoint=False,
        checkpoint_query_chunks=True,
        context_parallel_backend="ring",
    )

    template = cfg.model.config.discriminators[0]
    fields = []
    for layer in (7, 11, 15):
        field = deepcopy(template)
        field["representor"]["layers"] = [layer]
        fields.append(field)
    cfg.model.config.discriminators = fields
    cfg.model.config.latent_feature_spatial_pool = [1, 1] if size == "1p3b" else [2, 2]

    # Periodically monitor a fixed motion-sensitive prompt instead of a
    # dataset-dependent caption, so samples remain comparable over training.
    cfg.trainer.callbacks.qualitative_sample.every_n = 100
    cfg.trainer.callbacks.qualitative_sample.fixed_prompt = (
        "A golden retriever runs across a grassy field in bright natural sunlight, "
        "tail wagging, tongue out, cinematic lighting."
    )

    # Start a fresh latent-representer experiment. The base Wan checkpoint is
    # still loaded through model.config.pretrained_dcp; only GAN training state
    # from an older, decoder-backed discriminator is excluded here.
    cfg.checkpoint.load_path = ""
    cfg.checkpoint.prefer_load_path = False
    cfg.checkpoint.load_training_state = False
    cfg.checkpoint.strict_resume = True
    cfg.trainer.grad_accum_iter = 2
    cfg.job.name = f"nextgan-latent-base-{size}-layers7-11-15-pool{1 if size == '1p3b' else 2}"
    return cfg


def make_latent_config(*, size="1p3b"):
    """Public three-field recipe; only 14B pools spatial tokens by two."""
    cfg = make_config(size=size)
    model = cfg.model.config
    for field in model.discriminators:
        field["tracker"].update(
            ring_math_query_chunk_size=None,
            activation_checkpoint=False,
            checkpoint_query_chunks=False,
            ring_math_dtype="bfloat16",
        )
    cp = 4 if size == "1p3b" else 8
    model.fsdp_shard_size = cp
    model.decoder_pipeline_input_shape = None
    model.tracker_context_parallel_size = cp
    cfg.model_parallel.context_parallel_size = cp
    cfg.dataloader_train.shuffle_buffer = 128
    cfg.dataloader_val.shuffle_buffer = 4
    cfg.checkpoint.save_iter = 100
    cfg.job.name = f"nextgan-{size}-f81-layers7-11-15-pool{1 if size == '1p3b' else 2}"
    return cfg
