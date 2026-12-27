"""Shared F81 NextGAN builder for decoder-backed video representations.

Uses the common adversarial builder directly, without a Logistic or TBSM
experiment dependency."""

from method.configs.builders.adversarial import make_streaming_adversarial_config
from method.configs.builders.representors import (
    make_dinov3_vjepa2_videomaev2_discriminators,
    make_internvideo_next_dinov3_discriminators,
)


def make_config(*, size="1p3b"):
    # NextGAN fits gradients on detached representation tokens, so its
    # second-order graph stops at the tracker. Decoder backward is first-order.
    cfg = make_streaming_adversarial_config(
        loss_mode="nextgan", job_name="nextgan_video_base-adv",
        size=size,
    )
    cfg.checkpoint.save_iter = 250
    cfg.trainer.callbacks.qualitative_sample.every_n = 250
    if size == "14b":
        cfg.job.name = "nextgan_video_14b_base-adv"
    return cfg


def make_combination_config(*, size="1p3b", combination="dinov3_vjepa2_videomaev2"):
    """Select an encoder ensemble while keeping NextGAN's training layout."""
    if combination not in {"dinov3_vjepa2_videomaev2", "internvideo_next_dinov3"}:
        raise ValueError(
            "combination must be dinov3_vjepa2_videomaev2 or internvideo_next_dinov3"
        )
    cfg = make_config(size=size)
    model = cfg.model.config
    cfg.model_parallel.context_parallel_size = 8
    model.fsdp_shard_size = 8
    model.net.context_parallel_backend = "ring"
    model.net.sac_config.mode = "mm_only"
    # Each decoder subgroup must receive every token partition's feature VJP.
    # A tracker group spanning two decoder copies drops cross-copy terms.
    model.tracker_context_parallel_size = 4
    model.discriminators = (
        make_dinov3_vjepa2_videomaev2_discriminators()
        if combination == "dinov3_vjepa2_videomaev2"
        else make_internvideo_next_dinov3_discriminators()
    )
    model.decoder_pipeline_cuts = [13, 16, 18]
    cfg.dataloader_train.num_workers = 4
    cfg.dataloader_train.prefetch_factor = 4
    cfg.trainer.grad_clip_sanitize_nonfinite = True
    cfg.trainer.grad_accum_iter = 8
    cfg.trainer.callbacks.qualitative_sample.every_n = 100
    cfg.trainer.callbacks.qualitative_sample.fixed_prompt = (
        "A golden retriever runs across a grassy field in bright natural sunlight, "
        "tail wagging, tongue out, cinematic lighting."
    )
    cfg.checkpoint.load_path = ""
    cfg.checkpoint.prefer_load_path = False
    cfg.checkpoint.load_training_state = False
    cfg.checkpoint.strict_resume = True
    cfg.checkpoint.save_iter = 50
    if combination == "dinov3_vjepa2_videomaev2":
        cfg.job.name = (
            "nextgan_wan21_1p3b_f81_3n24g_cp8_fsdp8_three_representers-adv"
            if size == "1p3b" else "nextgan_wan21_14b_dinov3_vjepa2_videomaev2"
        )
    else:
        cfg.job.name = f"nextgan_wan21_{size}_internvideo_next_dinov3"
    return cfg
