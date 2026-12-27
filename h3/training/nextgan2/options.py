"""Declared nextGAN2 semantics, shared by construction and checkpoint validation."""

from __future__ import annotations

import math
from collections.abc import Mapping

DEFAULTS = {
    "enabled": True,
    "critic_updates": 1,
    "modality_mode": "joint_av",
    "lora_rank": 64,
    "lora_alpha": 64.0,
    "feature_layer": 24,
    "feature_layers": None,
    "pool_grid": 4,
    "latent_feature_spatial_pool": [2, 2],
    "hidden_dim": 1024,
    "depth": 4,
    "num_heads": 16,
    "mlp_dim": 4096,
    "spectral_norm": True,
    "compute_dtype": "fp32",
    "max_sequence_length": 16384,
    "critic_learning_rate": 1e-5,
    "num_steps": 4,
    "share_rollout": True,
    "random_schedule": False,
    "lambda": 0.0,
    "rho": 1.0,
    "normalize_v": False,
    "generator_tracker_query": "interpolation",
    "alpha_hidden": True,
    "normalize_tracker_guidance": False,
    "loss_weight": 1.0,
    "ema_enabled": True,
    "ema_decay": 0.999,
    "eval_use_ema": True,
    "v_head_enabled": False,
    "v_head_joint_av": True,
    "audio_loss_weight": 1.0,
    "representation_video_time_range": [0.0, 1.0],
    "representation_audio_time_range": [0.0, 1.0],
    "representation_noise_enabled": False,
    "representation_noise_sampling": "uniform",
    "representation_pair_noise": False,
    "representation_noise_base_range": [0.02, 0.98],
    "representation_video_noise_shift": 12.0,
    "representation_audio_noise_shift": 2.0,
    "v_loss_beta": 0.0,
}

IDENTITY = {
    "method": "nextgan2",
    "objective": "hidden_alpha_variational_tbsm_v1",
    "field": "direct_vector",
    "input_projection": "sn_linear_rmsnorm_silu",
    "output_projection": "zero_linear_without_output_norm",
    "tracker_attention": "fp32_efficient_sdpa_first_backward",
    "feature_normalization": "token_l2_sqrt_c",
    "feature_statistics": "none",
    "loss_reduction": "weighted_modality_means_per_sample",
    "generator_gradient": "query_and_bearing",
}


def resolve_options(options: Mapping) -> dict:
    from nextgan.generation import validate_v_head_options
    unknown = set(options) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"unknown nextGAN2 options: {sorted(unknown)}")
    resolved = {**DEFAULTS, **options}
    validate_v_head_options(resolved)
    from nextgan.representation import validate_spatial_pool
    validate_spatial_pool(resolved["latent_feature_spatial_pool"])
    from nextgan.representation import representation_layers
    representation_layers(resolved)
    fixed = {
        "enabled": True,
        "compute_dtype": "fp32",
        "lambda": 0.0,
        "rho": 1.0,
        "generator_tracker_query": "interpolation",
        "alpha_hidden": True,
        "normalize_tracker_guidance": False,
    }
    for name, expected in fixed.items():
        value = resolved[name]
        valid = (
            type(value) in (int, float)
            if type(expected) is float
            else type(value) is type(expected)
        )
        if not valid or value != expected:
            raise ValueError(f"nextGAN2 requires {name}={expected!r}")
    for name in (
        "share_rollout",
        "normalize_v",
        "random_schedule",
        "spectral_norm",
        "ema_enabled",
        "eval_use_ema",
        "representation_noise_enabled",
    ):
        if type(resolved[name]) is not bool:
            raise ValueError(f"nextGAN2 {name} must be boolean")
    for name in (
        "critic_updates",
        "lora_rank",
        "pool_grid",
        "hidden_dim",
        "depth",
        "num_heads",
        "mlp_dim",
        "max_sequence_length",
    ):
        if type(resolved[name]) is not int or resolved[name] < 1:
            raise ValueError(f"nextGAN2 {name} must be a positive integer")
    if type(resolved["num_steps"]) is not int or resolved["num_steps"] not in (1, 2, 3, 4):
        raise ValueError("nextGAN2 num_steps must be a cycle maximum in 1..4")
    if type(resolved["feature_layer"]) is not int or resolved["feature_layer"] < 0:
        raise ValueError("nextGAN2 feature_layer must be a nonnegative integer")
    if resolved["hidden_dim"] % resolved["num_heads"]:
        raise ValueError("nextGAN2 hidden_dim must be divisible by num_heads")
    for name in (
        "lora_alpha",
        "critic_learning_rate",
        "loss_weight",
        "ema_decay",
    ):
        value = resolved[name]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"nextGAN2 {name} must be finite")
        if name.endswith("decay"):
            if not 0 <= value < 1:
                raise ValueError(f"nextGAN2 {name} must lie in [0,1)")
        elif value <= 0:
            raise ValueError(f"nextGAN2 {name} must be positive")
    if type(resolved["representation_pair_noise"]) is not bool:
        raise ValueError("representation_pair_noise must be boolean")
    sampling = resolved["representation_noise_sampling"]
    if sampling not in {"uniform", "dmad"}:
        raise ValueError("unknown representation_noise_sampling")
    bounds = resolved["representation_noise_base_range"]
    if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
        or any(type(x) not in (int,float) or not math.isfinite(x) for x in bounds)
        or not 0 <= bounds[0] < bounds[1] <= 1):
        raise ValueError("invalid representation_noise_base_range")
    for name in ("representation_video_noise_shift", "representation_audio_noise_shift"):
        value = resolved[name]
        if type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {name}")
    if sampling == "dmad" and (not resolved["representation_noise_enabled"] or not resolved["representation_pair_noise"]):
        raise ValueError("DMAD sampling requires noisy paired representation")
    if resolved["representation_pair_noise"] and not resolved["representation_noise_enabled"]:
        raise ValueError("paired representation requires noise to be enabled")
    if resolved["modality_mode"] not in {"joint_av", "video_only_placeholder"}:
        raise ValueError(
            "nextGAN2 modality_mode must be joint_av or video_only_placeholder"
        )
    return resolved


def validate_checkpoint_options(application: Mapping, options: Mapping) -> None:
    saved = application.get("nextgan2_algorithm", {})
    if any(saved.get(key) != value for key, value in IDENTITY.items()):
        raise ValueError(
            "checkpoint does not contain the nextGAN2 variational algorithm contract"
        )
    trained, requested = (
        resolve_options({"share_rollout": False, "latent_feature_spatial_pool": None, **application["nextgan2"]}),
        resolve_options(options),
    )
    architecture = (
        "modality_mode",
        "lora_rank",
        "lora_alpha",
        "feature_layer",
        "feature_layers",
        "pool_grid",
        "latent_feature_spatial_pool",
        "hidden_dim",
        "depth",
        "num_heads",
        "mlp_dim",
        "spectral_norm",
        "compute_dtype",
        "max_sequence_length",
        "ema_enabled",
        "ema_decay",
        "normalize_v",
        "v_head_enabled",
        "v_head_joint_av",
        "audio_loss_weight",
        "representation_video_time_range",
        "representation_audio_time_range",
        "representation_noise_enabled",
        "representation_noise_sampling",
        "representation_pair_noise",
        "representation_noise_base_range",
        "representation_video_noise_shift",
        "representation_audio_noise_shift",
        "v_loss_beta",
    )
    mismatches = [name for name in architecture if trained[name] != requested[name]]
    if mismatches:
        raise ValueError(
            f"nextGAN2 checkpoint semantics differ: {', '.join(mismatches)}"
        )
    expected_bearing = (
        "sqrt_valid_d_unit_direction"
        if requested["normalize_v"]
        else "raw_displacement"
    )
    if saved.get("bearing_normalization") != expected_bearing:
        raise ValueError("nextGAN2 checkpoint bearing normalization differs")
