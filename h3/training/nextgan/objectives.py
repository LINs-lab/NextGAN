"""Exact joint-potential field matching, with explicit endpoint isolation."""

from __future__ import annotations

import torch
from torch import nn

from .tracker import freeze_parameters, freeze_spectral_norm
from .types import (
    AUDIO,
    VIDEO,
    FeatureMetadata,
    JointFeatures,
    ObjectiveResult,
    PotentialCondition,
)


def _fixed_condition(condition):
    return None if condition is None else condition.detach()


def _matched_metadata(real: JointFeatures, fake: JointFeatures) -> FeatureMetadata:
    if real.tokens.shape != fake.tokens.shape or real.tokens.device != fake.tokens.device:
        raise ValueError("real/fake features must have the same shape and device")
    rmeta = real.metadata.expanded(real.tokens)
    if real.metadata is not fake.metadata:
        fmeta = fake.metadata.expanded(fake.tokens)
        for name in ("modality_ids", "positions", "valid_mask", "channel_ids"):
            if not torch.equal(getattr(rmeta, name), getattr(fmeta, name)):
                raise ValueError(f"real/fake {name} must match for joint interpolation")
    return rmeta


def field_matching_loss(
    gradient: torch.Tensor,
    target: torch.Tensor,
    metadata: FeatureMetadata,
    *,
    mode: str = "b1",
) -> ObjectiveResult:
    """Reduce in the frozen feature coordinates, never the learned bottleneck."""
    if gradient.shape != target.shape:
        raise ValueError("field gradient and displacement target must have the same shape")
    meta = metadata.expanded(gradient)
    mode = mode.lower()
    if mode not in {"b0", "b1"}:
        raise ValueError("field matching mode must be b0 or b1")
    residual = torch.where(meta.valid_mask.unsqueeze(-1), gradient.float() - target.detach().float(), 0.0)
    squared = residual.square().sum(dim=-1)
    sums, counts, means = {}, {}, {}
    for name, modality in (("video", VIDEO), ("audio", AUDIO)):
        mask = meta.valid_mask & (meta.modality_ids == modality)
        counts[name] = mask.sum(dim=1) * gradient.shape[-1]
        sums[name] = torch.where(mask, squared, 0.0).sum(dim=1)
        means[name] = sums[name] / counts[name].clamp_min(1)
    if mode == "b1":
        if bool(((counts["video"] == 0) | (counts["audio"] == 0)).any()):
            raise ValueError("b1 requires observed video and audio tokens in every sample; use b0 for a single-modality reference")
        per_sample = 0.5 * (means["video"] + means["audio"])
    else:
        per_sample = (sums["video"] + sums["audio"]) / (counts["video"] + counts["audio"])
    loss = per_sample.mean()
    metrics = {"discriminator_loss": loss.detach()}
    for name, modality in (("video", VIDEO), ("audio", AUDIO)):
        metrics[f"field_mse_{name}"] = means[name].mean().detach()
        metrics[f"valid_elements_{name}"] = counts[name].float().mean().detach()
        # Diagnostics never retain the mixed-derivative graph. Normalizers
        # describe the same valid frozen feature elements as the actual loss.
        with torch.no_grad():
            mask = (meta.valid_mask & (meta.modality_ids == modality)).unsqueeze(-1)
            predicted = torch.where(mask, gradient.detach().float(), 0.0)
            expected = torch.where(mask, target.detach().float(), 0.0)
            predicted_norm = predicted.square().sum((1, 2)).sqrt()
            expected_norm = expected.square().sum((1, 2)).sqrt()
            dot = (predicted * expected).sum((1, 2))
            metrics[f"field_cosine_{name}"] = (dot / (predicted_norm * expected_norm).clamp_min(1e-12)).mean()
            metrics[f"field_norm_ratio_{name}"] = (predicted_norm / expected_norm.clamp_min(1e-12)).mean()
            root_elements = counts[name].clamp_min(1).sqrt()
            metrics[f"predicted_field_rms_{name}"] = (predicted_norm / root_elements).mean()
            metrics[f"target_field_rms_{name}"] = (expected_norm / root_elements).mean()
    return ObjectiveResult(loss, metrics)


def discriminator_objective(
    potential: nn.Module,
    real: JointFeatures,
    fake: JointFeatures,
    condition: PotentialCondition | torch.Tensor | None = None,
    *,
    mode: str = "b1",
    alpha: torch.Tensor | float | None = None,
    generator: torch.Generator | None = None,
) -> ObjectiveResult:
    """Refresh SN once, then train only potential parameters via mixed derivatives."""
    metadata = _matched_metadata(real, fake)
    batch = real.tokens.shape[0]
    if alpha is None:
        alpha = torch.rand(batch, 1, 1, device=real.tokens.device, generator=generator)
    else:
        alpha = torch.as_tensor(alpha, device=real.tokens.device, dtype=torch.float32)
        if alpha.numel() == 1:
            alpha = alpha.reshape(1).expand(batch)
        if alpha.numel() != batch or alpha.ndim > 3 or (alpha.ndim > 1 and any(size != 1 for size in alpha.shape[1:])):
            raise ValueError("alpha must be one scalar per sample")
        alpha = alpha.reshape(batch, 1, 1)
    if not bool((torch.isfinite(alpha) & (alpha >= 0) & (alpha <= 1)).all()):
        raise ValueError("alpha must be finite and lie in [0, 1]")
    real_tokens, fake_tokens = real.tokens.detach().float(), fake.tokens.detach().float()
    target = (real_tokens - fake_tokens).detach()
    query = (alpha.detach() * real_tokens + (1.0 - alpha.detach()) * fake_tokens).detach().requires_grad_(True)
    refresh = getattr(potential, "refresh_spectral_norm", None)
    if callable(refresh):
        refresh()
    with torch.enable_grad(), freeze_spectral_norm(potential):
        energy = potential(query, metadata, _fixed_condition(condition))
        if energy.shape != (batch,):
            raise ValueError("potential must return exactly one scalar per sample")
        gradient = torch.autograd.grad(energy.sum(), query, create_graph=True)[0]
        return field_matching_loss(gradient, target, metadata, mode=mode)


def generator_objective(
    potential: nn.Module,
    fake: JointFeatures,
    condition: PotentialCondition | torch.Tensor | None = None,
) -> ObjectiveResult:
    """Preserve G's input graph while fixing U parameters and SN state."""
    metadata = fake.metadata.expanded(fake.tokens)
    with freeze_parameters(potential), freeze_spectral_norm(potential):
        energy = potential(fake.tokens, metadata, _fixed_condition(condition))
        if energy.shape != (fake.tokens.shape[0],):
            raise ValueError("potential must return exactly one scalar per sample")
        loss = -(energy.float() / metadata.valid_mask.sum(dim=1)).mean()
    return ObjectiveResult(loss, {"generator_loss": loss.detach()})
