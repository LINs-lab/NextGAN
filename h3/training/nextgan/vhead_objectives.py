"""H3 auxiliary video velocity supervision at the final rollout state."""

from __future__ import annotations

import math
from numbers import Real

import torch

from .types import ObjectiveResult


def _valid_elements(mask: torch.Tensor | None, prediction: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return torch.ones_like(prediction, dtype=torch.bool)
    if not isinstance(mask, torch.Tensor):
        raise ValueError("video v-head mask must be a tensor")
    if mask.device != prediction.device:
        raise ValueError("video v-head mask must use the prediction device")
    batch, rows, channels = prediction.shape
    value = mask.detach()
    if value.shape == (rows,):
        value = value[None, :, None]
    elif value.shape == (batch, rows):
        value = value.unsqueeze(-1)
    elif value.shape not in {(batch, rows, 1), (batch, rows, channels)}:
        raise ValueError("video v-head mask must select target rows or target elements")
    if not bool(((value == 0) | (value == 1)).all()):
        raise ValueError("video v-head mask must contain finite binary values")
    valid = value.bool().expand_as(prediction)
    if bool((valid.flatten(1).sum(1) == 0).any()):
        raise ValueError("video v-head requires valid target elements in every sample")
    return valid


def video_v_head_objective(
    prediction: torch.Tensor,
    real_video: torch.Tensor,
    final_noise_video: torch.Tensor,
    *,
    beta: float,
    gan_loss: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> ObjectiveResult:
    """Combine NextGAN with a separate, fully trainable video v-head loss.

    H3 predicts ``real - noise`` rather than Wan's ``noise - real``. The noise
    must be the one that produced the *final* rollout input, including the last
    fresh re-noising tensor for multi-step rollouts. Endpoints and availability
    are fixed targets; only the velocity prediction and GAN loss retain graphs.
    This is rollout-state velocity supervision, not on-data flow matching.

    Inputs contain target video rows only, excluding image conditioning rows.
    Masks may select rows ([N], [B,N], [B,N,1]) or elements ([B,N,C]); their
    binary values select the exact denominator. All arithmetic is FP32.
    """
    if not isinstance(beta, Real) or isinstance(beta, bool):
        raise ValueError("enabled video v-head beta must be a finite number in (0, 1]")
    beta = float(beta)
    if not math.isfinite(beta) or not 0 < beta <= 1:
        raise ValueError("enabled video v-head beta must be a finite number in (0, 1]")
    if (
        not isinstance(prediction, torch.Tensor)
        or prediction.ndim != 3
        or min(prediction.shape) < 1
    ):
        raise ValueError("video v-head prediction must be nonempty [B,N,C]")
    for name, value in (
        ("prediction", prediction),
        ("real_video", real_video),
        ("final_noise_video", final_noise_video),
    ):
        if not isinstance(value, torch.Tensor) or value.shape != prediction.shape:
            raise ValueError(f"video v-head {name} must match prediction shape")
        if value.device != prediction.device:
            raise ValueError(f"video v-head {name} must use the prediction device")
        if not value.is_floating_point():
            raise ValueError(f"video v-head {name} must be floating point")
    if (
        not isinstance(gan_loss, torch.Tensor)
        or gan_loss.ndim != 0
        or not gan_loss.is_floating_point()
    ):
        raise ValueError("video v-head gan_loss must be a floating-point scalar")
    if gan_loss.device != prediction.device:
        raise ValueError("video v-head gan_loss must use the prediction device")

    valid = _valid_elements(mask, prediction)
    target = real_video.detach().float() - final_noise_video.detach().float()
    residual = torch.where(valid, prediction.float() - target, 0.0)
    if not bool(torch.isfinite(residual).all()) or not bool(torch.isfinite(gan_loss)):
        raise ValueError("video v-head valid residuals and GAN loss must be finite")
    valid_elements = valid.sum().to(dtype=torch.float32)
    v_loss = (residual.square().flatten(1).sum(1) / valid.flatten(1).sum(1)).mean()
    gan = gan_loss.float()
    total = (1.0 - beta) * gan + beta * v_loss
    return ObjectiveResult(
        total,
        {
            "generator_gan_loss": gan.detach(),
            "v_loss": v_loss.detach(),
            "v_loss_beta": total.new_tensor(beta),
            "generator_total_loss": total.detach(),
            "v_valid_elements": valid_elements.detach(),
        },
    )


__all__ = ["video_v_head_objective"]


def joint_v_head_objective(prediction_video, real_video, final_noise_video, *,
                         prediction_audio, real_audio, final_noise_audio,
                         audio_mask=None, audio_loss_weight=1.0, beta, gan_loss):
    from .modality_reduction import masked_sample_mean, combine_modalities
    video = video_v_head_objective(prediction_video, real_video, final_noise_video,
                                  beta=beta, gan_loss=gan_loss)
    if prediction_audio is None or prediction_audio.shape != real_audio.shape or real_audio.shape != final_noise_audio.shape:
        raise ValueError("joint auxiliary audio velocity/real/noise shapes must match")
    if prediction_audio.device != real_audio.device or prediction_audio.device != final_noise_audio.device:
        raise ValueError("joint auxiliary audio tensors must share a device")
    mask = torch.ones_like(prediction_audio, dtype=torch.bool) if audio_mask is None else audio_mask.detach()
    if mask.ndim == 1:
        mask = mask[:, None, None] if mask.numel() == prediction_audio.shape[0] else mask[None, :, None]
    elif mask.ndim == 2:
        mask = mask.unsqueeze(-1)
    if mask.device != prediction_audio.device or not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("joint auxiliary audio mask must be binary on the prediction device")
    target = (real_audio.float() - final_noise_audio.float()).detach()
    error = torch.where(mask.bool(), prediction_audio.float() - target, 0.0)
    if not bool(torch.isfinite(error).all()):
        raise ValueError("joint auxiliary valid audio residual must be finite")
    audio, present = masked_sample_mean(error.square(), mask)
    vtarget = (real_video.float() - final_noise_video.float()).detach()
    vmeans = (prediction_video.float() - vtarget).square().flatten(1).mean(1)
    auxiliary = combine_modalities(vmeans, audio, torch.ones_like(present), present, audio_loss_weight)
    total = (1-beta) * gan_loss.float() + beta * auxiliary
    return ObjectiveResult(total, {**video.metrics,
        "v_loss": auxiliary.detach(), "v_loss_video": vmeans.mean().detach(),
        "v_loss_audio": audio.mean().detach(), "generator_total_loss": total.detach(),
        "audio_loss_weight": total.new_tensor(audio_loss_weight),
        "v_audio_valid_elements": mask.bool().expand_as(prediction_audio).sum().detach()})


def rollout_v_head_objective(sampled, batch, options, gan_loss):
    if not options.get("v_head_joint_av", True):
        return video_v_head_objective(sampled.auxiliary_video_velocity,
            batch["target_video_rows"], sampled.final_noise.video,
            beta=options["v_loss_beta"], gan_loss=gan_loss)
    return joint_v_head_objective(sampled.auxiliary_video_velocity,
        batch["target_video_rows"], sampled.final_noise.video,
        prediction_audio=sampled.auxiliary_audio_velocity,
        real_audio=batch["target_audio_rows"], final_noise_audio=sampled.final_noise.audio,
        audio_mask=batch.get("audio_loss_mask"),
        audio_loss_weight=options.get("audio_loss_weight", 1.0),
        beta=options["v_loss_beta"], gan_loss=gan_loss)
