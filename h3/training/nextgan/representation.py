"""Joint H3 representation; this module never owns a second H3 model."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .types import AUDIO, VIDEO, FeatureMetadata, JointFeatures


def resolve_modality_mode(options: Mapping[str, Any]) -> str:
    """Keep joint AV admission strict; placeholder training is explicitly opt-in."""
    mode = str(options.get("modality_mode", "joint_av"))
    if mode not in {"joint_av", "video_only_placeholder"}:
        raise ValueError("NextGAN modality_mode must be joint_av or video_only_placeholder")
    return mode


def options_for_batch(options: Mapping[str, Any], batch: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve an explicitly admitted Native source without inferring missing audio."""
    source = batch.get("h3_source")
    if source is None:
        return options
    if not isinstance(source, Mapping) or not source.get("name") or "modality_mode" not in source:
        raise ValueError("H3 mixed batches require declared source name and modality_mode")
    mode = resolve_modality_mode(source)
    mask = torch.as_tensor(batch["audio_loss_mask"])
    if mask.numel() != 1 or not bool((mask == int(mode == "joint_av")).all()):
        raise ValueError("H3 source audio mask differs from its declared modality")
    return {**options, "modality_mode": mode}


def prepare_modality_batch(batch: Mapping[str, Any], *, modality_mode: str) -> dict[str, Any]:
    """Never treat a missing track, cached silence, or cached real audio as supervision."""
    result = dict(batch)
    if resolve_modality_mode({"modality_mode": modality_mode}) == "video_only_placeholder":
        audio = batch["target_audio_rows"]
        result["target_audio_rows"] = torch.zeros_like(audio)
        result["audio_loss_mask"] = torch.zeros(
            audio.shape[0], device=audio.device, dtype=torch.float32
        )
    return result


def _scalar_time(value: float | torch.Tensor, name: str) -> float:
    value = torch.as_tensor(value).detach()
    if value.numel() != 1:
        raise ValueError(f"{name} must be scalar for H3's shared packed layout")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be a finite network time in [0, 1]")
    return result


def representation_times(options):
    times = []
    for modality in ("video", "audio"):
        bounds = options.get(f"representation_{modality}_time_range", [0.0, 1.0])
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("representation time range must contain two endpoints")
        low, high = (_scalar_time(value, "representation time") for value in bounds)
        if low > high:
            raise ValueError("representation time range must be ordered")
        times.append((low + high) / 2.0)
    return tuple(times)


def sample_representation_times(options, device, generator):
    """Sample paired Native H3 times under the selected noise policy."""
    representation_times(options)
    if options.get("representation_noise_sampling", "uniform") == "uniform":
        times = []
        for modality in ("video", "audio"):
            low, high = options.get(f"representation_{modality}_time_range", [0., 1.])
            times.append(float(low) if low == high else float(
                torch.rand((), device=device, generator=generator)*(high-low)+low))
        if resolve_modality_mode(options) == "video_only_placeholder":
            times[1] = 1.
        return tuple(times)
    low, high = options.get("representation_noise_base_range", [.02, .98])
    u = torch.rand((), device=device, generator=generator) * (high-low) + low
    times = []
    for modality in ("video", "audio"):
        shift = options.get(f"representation_{modality}_noise_shift", 12. if modality == "video" else 2.)
        sigma = shift*u / (1+(shift-1)*u)
        times.append(float(1-sigma))
    if resolve_modality_mode(options) == "video_only_placeholder":
        times[1] = 1.
    return tuple(times)


def build_representation_inputs(
    batch, video, audio, options, condition_t=0.999, *, generator=None, feature_times=None,
):
    """Optional RF noise on target rows, with matching Native H3 network time.

    H3 uses t=1 for clean data and t=0 for noise. Packed H3 admission requires
    batch size one and scalar times, sampled independently for video/audio.
    The caller's step/DP-seeded generator gives identical inputs within USP.
    Condition rows are packed unchanged by the Native H3 condition builder.
    """
    times = representation_times(options)
    enabled = options.get("representation_noise_enabled", False)
    if type(enabled) is not bool:
        raise ValueError("representation_noise_enabled must be boolean")
    mode = resolve_modality_mode(options)
    if enabled:
        if generator is None:
            raise ValueError("noisy H3 representation requires a synchronized generator")
        if video.shape[0] != 1 or audio.shape[0] != 1:
            raise ValueError("noisy H3 representation requires batch_size=1")
        if feature_times is None and options.get("representation_noise_sampling", "uniform") == "dmad":
            feature_times = sample_representation_times(options, video.device, generator)
        if feature_times is not None:
            if len(feature_times) != 2:
                raise ValueError("feature_times must contain video/audio times")
            feature_times = tuple(_scalar_time(t, "feature_times") for t in feature_times)
        rows, sampled_times = [], []
        for modality, latent in (("video", video), ("audio", audio)):
            if modality == "audio" and mode == "video_only_placeholder":
                rows.append(torch.zeros_like(latent))
                sampled_times.append(1.0)
                continue
            low, high = options.get(f"representation_{modality}_time_range", [0.0, 1.0])
            t = feature_times[len(sampled_times)] if feature_times is not None else float(low) if low == high else float(
                torch.rand((), device=latent.device, generator=generator)
                * (high - low) + low
            )
            noise = torch.randn(latent.shape, device=latent.device,
                                dtype=torch.float32, generator=generator)
            rows.append(t * latent.float() + (1.0 - t) * noise)
            sampled_times.append(t)
        video, audio = rows
        times = tuple(sampled_times)
    return build_h3_forward_kwargs(
        batch, video, audio, *times, condition_t, modality_mode=mode,
    ), times


def representation_layers(options):
    """Ordered block outputs; null keeps the historical single-layer contract."""
    layers = options.get("feature_layers")
    if layers is None:
        layers = [options.get("feature_layer", 24)]
    if (not isinstance(layers, (tuple, list)) or not layers
            or any(type(layer) is not int or layer < 0 for layer in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError("feature_layers must be nonempty, unique nonnegative block indices")
    return tuple(layers)


def build_h3_forward_kwargs(
    batch: Mapping[str, Any],
    video: torch.Tensor,
    audio: torch.Tensor,
    t_video: float | torch.Tensor,
    t_audio: float | torch.Tensor,
    condition_t: float = 0.999,
    *,
    modality_mode: str = "joint_av",
) -> dict[str, Any]:
    """Use the Native H3 packer for fixed references and target-only state."""
    from fl2va.model import forward_inputs as build_h3_forward_inputs

    return build_h3_forward_inputs(
        batch, video, audio, t_video, t_audio, condition_t,
        modality_mode=resolve_modality_mode({"modality_mode": modality_mode}),
    )


def _video_geometry(
    batch: Mapping[str, Any], patch_size: tuple[int, int, int]
) -> tuple[int, int, int]:
    geometry = tuple(
        int(batch[key]) for key in ("num_latent_frames", "latent_height", "latent_width")
    )
    if len(patch_size) != 3 or any(size < 1 for size in patch_size):
        raise ValueError("patch_size must contain three positive dimensions")
    if any(size < 1 or size % patch for size, patch in zip(geometry, patch_size, strict=True)):
        raise ValueError("video latent geometry must be positive and divisible by patch_size")
    return tuple(size // patch for size, patch in zip(geometry, patch_size, strict=True))


def normalize_features(tokens: torch.Tensor, *, epsilon: float = 1.0e-6) -> torch.Tensor:
    """Per-token FP32 L2 normalization with the source sqrt(C) scale."""
    if tokens.ndim != 3 or tokens.shape[-1] < 1:
        raise ValueError("features must have shape [B,N,C]")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("feature normalization epsilon must be positive and finite")
    value = tokens.float()
    return value * (
        math.sqrt(value.shape[-1]) / value.norm(dim=-1, keepdim=True).clamp_min(epsilon)
    )


def features_from_packed(
    packed: torch.Tensor,
    batch: Mapping[str, Any],
    *,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    pool_grid: int = 4,
    spatial_pool: tuple[int, int] | list[int] | None = None,
    max_tokens: int | None = 4096,
    require_audio: bool = True,
    normalize: bool = True,
) -> JointFeatures:
    """Select target rows, pool video space, and retain codec position metadata.

    ``packed`` must already be globally gathered and unpadded by H3's feature
    forward. Video rows are time/height/width-major; audio is channel/time-major.
    Pool the positions with the identical spatial bins, preserving nonuniform
    codec time coordinates and left/right channel identity.
    """
    if packed.ndim != 3 or min(packed.shape) < 1:
        raise ValueError("packed H3 features must be nonempty [B,N,C]")
    if type(pool_grid) is not int or pool_grid < 1:
        raise ValueError("pool_grid must be a positive integer")
    positions = batch["position_ids"].to(device=packed.device, dtype=torch.float32)
    if positions.shape != (packed.shape[1], 3):
        raise ValueError("features must be gathered/unpadded to the cached packed layout")
    cv, ca = int(batch["num_condition_video_rows"]), int(batch["num_condition_audio_rows"])
    vi = batch["video_indices"].to(device=packed.device, dtype=torch.long)
    ai = batch["audio_indices"].to(device=packed.device, dtype=torch.long)
    if not 0 <= cv <= vi.numel() or not 0 <= ca <= ai.numel():
        raise ValueError("condition row counts are outside the modality layout")
    vi, ai = vi[cv:], ai[ca:]
    frames, height, width = _video_geometry(batch, tuple(patch_size))
    if vi.numel() != frames * height * width:
        raise ValueError("target video indices do not match latent patch geometry")
    audio_length = int(batch["num_audio_latents"])
    if audio_length < 1 or ai.numel() != 2 * audio_length:
        raise ValueError("NextGAN requires complete stereo audio rows in channel/time order")
    batch_size, _, channels = packed.shape
    video = packed.index_select(1, vi).float().reshape(batch_size, frames, height, width, channels)
    video_positions = positions.index_select(0, vi).reshape(frames, height, width, 3)
    if spatial_pool is None:
        # Historical fixed output-grid representation, retained for old contracts.
        grid = (min(height, pool_grid), min(width, pool_grid))
        video = video.permute(0, 1, 4, 2, 3).reshape(batch_size * frames, channels, height, width)
        video = F.adaptive_avg_pool2d(video, grid)
        video = video.reshape(batch_size, frames, channels, *grid).permute(0, 1, 3, 4, 2)
        video_positions = F.adaptive_avg_pool2d(video_positions.permute(0, 3, 1, 2), grid)
        video_positions = video_positions.permute(0, 2, 3, 1)
    else:
        validate_spatial_pool(spatial_pool)
        ph, pw = spatial_pool
        # Same local spatial operator as video_rcm. H3 cached patch grids can
        # be odd: retain edge cells with valid-element means, without pooling T.
        pool = lambda x: F.avg_pool3d(x, kernel_size=(1, ph, pw), stride=(1, ph, pw),
                                    ceil_mode=True, count_include_pad=False)
        video = pool(video.permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1)
        video_positions = pool(video_positions.permute(3, 0, 1, 2).unsqueeze(0))
        video_positions = video_positions.squeeze(0).permute(1, 2, 3, 0)
    video = video.reshape(batch_size, -1, channels)
    video_positions = video_positions.reshape(-1, 3)
    audio = packed.index_select(1, ai)
    count_video, count_audio = video.shape[1], audio.shape[1]
    if max_tokens is not None and count_video + count_audio > max_tokens:
        raise ValueError(
            f"pooled joint feature length {count_video + count_audio} exceeds {max_tokens}; "
            "configure a larger local spatial pool or a matching sequence limit"
        )
    available = batch.get("audio_loss_mask")
    if available is None:
        if require_audio:
            raise ValueError("audio_loss_mask is required for joint training admission")
        audio_valid = torch.ones(batch_size, device=packed.device, dtype=torch.bool)
    else:
        available = torch.as_tensor(available, device=packed.device).reshape(-1)
        if available.numel() != batch_size or not bool(((available == 0) | (available == 1)).all()):
            raise ValueError(
                "audio_loss_mask must contain one binary availability value per sample"
            )
        audio_valid = available.bool()
        if require_audio and not bool(audio_valid.all()):
            raise ValueError(
                "joint NextGAN requires valid paired audio, not missing-track placeholders"
            )
    ids = torch.cat(
        (
            torch.full((count_video,), VIDEO, device=packed.device, dtype=torch.long),
            torch.full((count_audio,), AUDIO, device=packed.device, dtype=torch.long),
        )
    )
    valid = torch.cat(
        (
            torch.ones((batch_size, count_video), device=packed.device, dtype=torch.bool),
            audio_valid[:, None].expand(-1, count_audio),
        ),
        dim=1,
    )
    channel_ids = torch.cat(
        (
            torch.full((count_video,), -1, device=packed.device, dtype=torch.long),
            torch.arange(2, device=packed.device).repeat_interleave(audio_length),
        )
    )
    metadata = FeatureMetadata(
        modality_ids=ids,
        positions=torch.cat((video_positions, positions.index_select(0, ai)), dim=0),
        valid_mask=valid,
        channel_ids=channel_ids,
    )
    tokens = torch.cat((video, audio.float()), dim=1)
    return JointFeatures(normalize_features(tokens) if normalize else tokens, metadata)


def extract_joint_features(
    transformer: nn.Module,
    model_inputs: Mapping[str, Any],
    *,
    batch: Mapping[str, Any],
    layer: int | tuple[int, ...] | list[int],
    pool_grid: int = 4,
    spatial_pool: tuple[int, int] | list[int] | None = None,
    max_tokens: int | None = 4096,
    require_audio: bool = True,
    normalize: bool = True,
) -> JointFeatures:
    """Run base-mode R without disabling input autograd or owning its parameters.

    The caller chooses grad/no-grad by phase and provides the fixed network
    times/condition augmentation. Native H3 owns differentiable USP gathering;
    this method only slices/pools its global feature result.
    """
    layers = representation_layers({"feature_layers": layer if isinstance(layer, (tuple, list)) else [layer]})
    inputs = dict(model_inputs)
    inputs.update(
        adapter_mode="base", feature_layers=layers, features_only=True, return_dict=True
    )
    output = transformer(**inputs)
    if output.features is None or any(index not in output.features for index in layers):
        raise RuntimeError("H3 did not return the requested explicit feature layer")
    # Pool before concatenating: neither condition rows nor packed full-resolution
    # activations are tripled in tracker space. Equal per-layer norm prevents a
    # large-magnitude block from dominating the variational displacement.
    features = [features_from_packed(
        output.features[index], batch,
        patch_size=tuple(transformer.config.patch_size), pool_grid=pool_grid,
        spatial_pool=spatial_pool, max_tokens=max_tokens,
        require_audio=require_audio, normalize=normalize or len(layers) > 1,
    ) for index in layers]
    if len(features) == 1:
        return features[0]
    return JointFeatures(torch.cat([value.tokens for value in features], dim=-1), features[0].metadata)


__all__ = [
    "build_h3_forward_kwargs",
    "extract_joint_features",
    "features_from_packed",
    "normalize_features",
    "prepare_modality_batch",
    "resolve_modality_mode",
]


def validate_spatial_pool(pool):
    if pool is not None and (not isinstance(pool, (tuple, list)) or len(pool) != 2
                            or any(type(value) is not int or value < 1 for value in pool)):
        raise ValueError("latent_feature_spatial_pool must be null or two positive integers")
