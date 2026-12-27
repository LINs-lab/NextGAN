"""The ImageNet/video variational TBSM equations in native H3 feature space."""

from __future__ import annotations

import torch

from nextgan.objectives import _matched_metadata
from nextgan.tracker import freeze_spectral_norm
from nextgan.types import AUDIO, VIDEO, ObjectiveResult

from .tracker import fixed_tracker
from nextgan.modality_reduction import modality_means


def mean_valid(values, metadata):
    valid = metadata.expanded(values).valid_mask.unsqueeze(-1)
    count = valid.sum((1, 2)) * values.shape[-1]
    return (torch.where(valid, values, 0.0).sum((1, 2)) / count).mean()


def normalized_bearing(real, fake, metadata):
    valid = metadata.expanded(real).valid_mask.unsqueeze(-1)
    delta = torch.where(valid, real.float() - fake.float(), 0.0)
    radius = delta.flatten(1).norm(dim=1).view(-1, 1, 1)
    dimension = valid.sum((1, 2)).float().view(-1, 1, 1) * real.shape[-1]
    return delta * dimension.sqrt() / (radius + 1e-6)


def bearing(real, fake, metadata, *, normalize_v):
    if type(normalize_v) is not bool:
        raise ValueError("normalize_v must be boolean")
    if normalize_v:
        return normalized_bearing(real, fake, metadata)
    valid = metadata.expanded(real).valid_mask.unsqueeze(-1)
    return torch.where(valid, real.float() - fake.float(), 0.0)


def interpolate(real, fake, *, generator=None, alpha=None):
    batch = real.shape[0]
    if alpha is None:
        alpha = torch.rand(batch, 1, 1, device=real.device, generator=generator)
    alpha = torch.as_tensor(alpha, device=real.device, dtype=torch.float32).detach()
    if alpha.numel() == 1:
        alpha = alpha.reshape(1).expand(batch)
    if (
        alpha.numel() != batch
        or alpha.ndim > 3
        or (alpha.ndim > 1 and any(size != 1 for size in alpha.shape[1:]))
    ):
        raise ValueError("alpha must be one scalar per sample")
    if not bool((torch.isfinite(alpha) & (alpha >= 0) & (alpha <= 1)).all()):
        raise ValueError("alpha must be finite and lie in [0,1]")
    alpha = alpha.reshape(batch, 1, 1)
    return alpha * real + (1 - alpha) * fake


def _metrics(field, bearing, metadata):
    metrics = {
        "tracker_field_rms": mean_valid(field.detach().square(), metadata).sqrt(),
        "bearing_rms": mean_valid(bearing.detach().square(), metadata).sqrt(),
    }
    meta = metadata.expanded(field)
    for name, modality in (("video", VIDEO), ("audio", AUDIO)):
        mask = (meta.valid_mask & (meta.modality_ids == modality)).unsqueeze(-1)
        from nextgan.modality_reduction import masked_sample_mean
        residual = torch.where(mask, field.detach() - bearing.detach(), 0.0)
        metrics[f"field_mse_{name}"] = masked_sample_mean(residual.square(), mask)[0].mean()
    return metrics


def tracker_objective(
    tracker,
    real,
    fake,
    condition=None,
    *,
    generator=None,
    alpha=None,
    loss_weight=1.0,
    normalize_v=False,
    audio_loss_weight=1.0,
):
    metadata = _matched_metadata(real, fake)
    r, p = tracker.normalize_pair(
        real.tokens, fake.tokens, metadata, detach_fake=True
    )
    target = bearing(r, p, metadata, normalize_v=normalize_v).detach()
    query = interpolate(r, p, generator=generator, alpha=alpha)
    tracker.refresh_spectral_norm()
    with freeze_spectral_norm(tracker):
        field = tracker(
            query, metadata, None if condition is None else condition.detach()
        )
    raw_loss, video_mse, audio_mse = modality_means((field - target).square(), metadata, audio_loss_weight)
    loss = loss_weight * raw_loss / (raw_loss.detach() + 1e-8)
    return ObjectiveResult(
        loss, {"tracker_mse": raw_loss.detach(), **_metrics(field, target, metadata),
         "tracker_mse_video": video_mse.detach(), "tracker_mse_audio": audio_mse.detach()}
    )


def generator_objective(
    tracker,
    real,
    fake,
    condition=None,
    *,
    generator=None,
    alpha=None,
    loss_weight=1.0,
    normalize_v=False,
    audio_loss_weight=1.0,
):
    metadata = _matched_metadata(real, fake)
    r, p = tracker.normalize_pair(
        real.tokens, fake.tokens, metadata, detach_fake=False
    )
    target = bearing(r, p, metadata, normalize_v=normalize_v)  # keep this gradient path
    query = interpolate(r, p, generator=generator, alpha=alpha)  # and this one
    with fixed_tracker(tracker):
        field = tracker(
            query, metadata, None if condition is None else condition.detach()
        )
    alignment = modality_means(2 * field * target, metadata, audio_loss_weight)[0]
    energy = modality_means(field.square(), metadata, audio_loss_weight)[0]
    raw, video_gan, audio_gan = modality_means(2 * field * target - field.square(), metadata, audio_loss_weight)
    loss = loss_weight * raw
    return ObjectiveResult(
        loss,
        {
            "generator_loss": loss.detach(),
            "generator_gan_video": video_gan.detach(),
            "generator_gan_audio": audio_gan.detach(),
            "generator_alignment": alignment.detach(),
            "generator_field_energy": energy.detach(),
            **_metrics(field, target, metadata),
        },
    )
