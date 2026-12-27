"""Logistic runtime settings shared by the two retained encoder combinations."""

from copy import deepcopy

from method.configs.builders.adversarial import (
    make_adversarial_config,
    make_streaming_adversarial_config,
)
from method.configs.defaults.optimizer import AdamWConfig


def make_logistic_combination_config(*, size, job_name, discriminators):
    """Keep each size's existing Logistic training setup and select its fields."""
    if size == "1p3b":
        cfg = make_streaming_adversarial_config(
            loss_mode="logistic", size=size, job_name=job_name,
        )
    elif size == "14b":
        cfg = make_adversarial_config(
            loss_mode="logistic",
            size=size,
            job_name=job_name,
            context_parallel_size=8,
            fsdp_shard_size=8,
            tracker_context_parallel=True,
            critic_steps=2,
            decoder_pipeline_stages=4,
            decoder_pipeline_temporal_chunk_size=1,
            decoder_pipeline_input_shape=(1, 16, 21, 60, 104),
            decoder_pipeline_cuts=(13, 16, 18),
        )
        cfg.model.config.tracker_context_parallel_size = 4
        # Preserve the existing 14B optimizer and held-out split.
        cfg.optimizer = deepcopy(AdamWConfig)
        cfg.optimizer.lr = 1.0e-5
        cfg.optimizer.weight_decay = 0.01
        cfg.trainer.run_validation = False
        cfg.trainer.validation_iter = 1_000_000
        cfg.trainer.callbacks.qualitative_sample.every_n = 100
        cfg.trainer.callbacks.qualitative_sample.run_at_start = False
        cfg.trainer.callbacks.qualitative_sample.run_on_resume = False
        cfg.trainer.logging_iter = 1
        cfg.checkpoint.save_iter = 100
        cfg.checkpoint.load_training_state = True
        cfg.checkpoint.strict_resume = True
        cfg.trainer.grad_clip_sanitize_nonfinite = True
    else:
        raise ValueError("size must be 1p3b or 14b")
    cfg.model.config.discriminators = discriminators
    return cfg
