"""Extract real features for the joint audio and video objective."""

from __future__ import annotations

import torch

from .representation import (
    build_representation_inputs,
    extract_joint_features,
    options_for_batch,
    representation_layers,
    resolve_modality_mode,
)


def real_training_features(
    model,
    batch,
    step,
    *,
    phase,
    method,
    options,
    condition_t,
    normalize,
    generator_needs_real=False,
    generator=None,
    feature_times=None,
):
    """Extract the real endpoint without changing fake input gradients."""
    if phase not in {"critic", "generator"}:
        raise ValueError("real feature phase must be critic or generator")
    options = options_for_batch(options, batch)
    noisy = options.get("representation_noise_enabled", False)
    # Recompute the real features. A noisy representation must draw a fresh endpoint.
    modality_mode = resolve_modality_mode(options)
    require_audio = modality_mode == "joint_av"
    with torch.no_grad():
        inputs, sampled_times = build_representation_inputs(
            batch,
            batch["target_video_rows"].float(),
            batch["target_audio_rows"].float(),
            options,
            condition_t,
            generator=generator,
            **({"feature_times": feature_times} if feature_times is not None else {}),
        )
        real = extract_joint_features(
            model.transformer,
            inputs,
            batch=batch,
            layer=representation_layers(options),
            pool_grid=int(options.get("pool_grid", 4)),
            spatial_pool=tuple(options["latent_feature_spatial_pool"]) if options.get("latent_feature_spatial_pool") is not None else None,
            max_tokens=int(options.get("max_sequence_length", 4096)),
            require_audio=require_audio,
            normalize=normalize,
        ).detach()
    metrics = {"real_feature_nfe": 1, "real_features_reused": 0}
    if noisy:
        metrics.update(real_representation_time_video=sampled_times[0],
                       real_representation_time_audio=sampled_times[1])
    return real, metrics


def ensure_real_features_consumed(model):
    if getattr(model, "_shared_real_features", None) is not None:
        raise ValueError("checkpoint boundary contains an unconsumed real R representation")
