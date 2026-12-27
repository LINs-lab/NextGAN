"""Tensor-only joint H3 RCM sampling, with only the final step differentiable.

The velocity callback owns H3 packing and fixed conditioning. This module owns
only latent states, noise, and time: H3 predicts ``clean - noise``, and its
network time is ``1 - sigma``. Intermediate steps predict clean latents and
re-noise them; this is not an Euler sampler.

Generators are explicit so the recipe can isolate phase/step randomness and
checkpoint it. A shared generator draws video and audio noise separately; the
noise tensors are never shared between modalities or between rollout steps.
Distributed callers must synchronize their generators (and initial states)
within each USP sample group before calling these functions.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from .types import JointAVState

JointVelocity = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]
JointAuxiliaryVelocity = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]

_FIXED_INTERMEDIATE_ANGLES = (1.3, 1.0, 0.6)


@dataclass(frozen=True)
class JointAVRollout:
    """Clean AV prediction and the actual number of joint callback calls."""

    state: JointAVState
    nfe: int
    u_schedule: torch.Tensor
    final_noise: JointAVState | None = None
    auxiliary_video_velocity: torch.Tensor | None = None
    auxiliary_audio_velocity: torch.Tensor | None = None


def _validate_shift(shift: float) -> None:
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError(f"flow shift must be positive and finite, got {shift}")


def _validate_num_steps(num_steps: int) -> None:
    if (
        isinstance(num_steps, bool)
        or not isinstance(num_steps, int)
        or not 1 <= num_steps <= 4
    ):
        raise ValueError("num_steps must be an integer from 1 through 4")


def shifted_sigma(u: torch.Tensor, shift: float) -> torch.Tensor:
    """Map shared base time to a modality's FP32 RF noise fraction."""
    _validate_shift(shift)
    u = u.float()
    return shift * u / (1.0 + (shift - 1.0) * u)


def _inverse_shift(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    return sigma / (shift - (shift - 1.0) * sigma)


def fixed_u_schedule(
    num_steps: int,
    *,
    video_shift: float = 12.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return ``[N+1]`` FP32 deployment times, using source RCM prefixes.

    The intermediate video sigmas come from source angles (1.3, 1.0, 0.6),
    mapped back through the selected video shift. The initial state is pure
    noise (u=1), and the terminal u=0 does not require a model call. In
    particular, two-step sampling uses the first intermediate point.
    """
    _validate_num_steps(num_steps)
    _validate_shift(video_shift)
    sigmas = [
        math.sin(theta) / (math.cos(theta) + math.sin(theta))
        for theta in _FIXED_INTERMEDIATE_ANGLES[: num_steps - 1]
    ]
    interior = [value / (video_shift - (video_shift - 1.0) * value) for value in sigmas]
    return torch.tensor([1.0, *interior, 0.0], dtype=torch.float32, device=device)


def sample_training_u_schedule(
    num_steps: int,
    *,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
    batch_size: int = 1,
    video_shift: float = 12.0,
    mean: float = 0.0,
    std: float = 1.6,
    sigma_epsilon: float = 1.0e-5,
) -> torch.Tensor:
    """Return ``[N+1, B]`` random times preserving the source video marginal.

    Sample video sigma as sigmoid(N(mean, std**2)), take a running minimum,
    then invert the video shift to obtain the shared u. Equal consecutive
    times are intentionally allowed. The endpoint clamp is a small numerical
    guard beyond the source distribution; its value is explicit in the API.
    The recipe chooses N from completed G updates, independently of D steps.
    """
    _validate_num_steps(num_steps)
    _validate_shift(video_shift)
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if not math.isfinite(mean) or not math.isfinite(std) or std < 0:
        raise ValueError("mean must be finite and std must be finite and nonnegative")
    if not math.isfinite(sigma_epsilon) or not 0 < sigma_epsilon < 0.5:
        raise ValueError("sigma_epsilon must be finite and between zero and one half")
    start = torch.ones((1, batch_size), dtype=torch.float32, device=device)
    end = torch.zeros_like(start)
    if num_steps == 1:
        return torch.cat((start, end), dim=0)
    z = torch.randn(
        (num_steps - 1, batch_size),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    sigma = torch.sigmoid(mean + std * z).clamp(sigma_epsilon, 1.0 - sigma_epsilon)
    sigma = torch.cummin(sigma, dim=0).values
    return torch.cat((start, _inverse_shift(sigma, video_shift), end), dim=0)


def sample_initial_state(
    video_shape: Sequence[int],
    audio_shape: Sequence[int],
    *,
    generator: torch.Generator,
    device: torch.device | str,
) -> JointAVState:
    """Draw separate video/audio pure-noise states in FP32 at u=1."""
    video_shape, audio_shape = tuple(video_shape), tuple(audio_shape)
    for shape in (video_shape, audio_shape):
        if len(shape) < 2 or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 1
            for size in shape
        ):
            raise ValueError(
                "AV shapes must include batch and nonempty latent dimensions"
            )
    if video_shape[0] != audio_shape[0]:
        raise ValueError("video and audio batch sizes must match")
    return JointAVState(
        video=torch.randn(
            video_shape, generator=generator, device=device, dtype=torch.float32
        ),
        audio=torch.randn(
            audio_shape, generator=generator, device=device, dtype=torch.float32
        ),
    )


def _validated_schedule(
    schedule: torch.Tensor | Sequence[float], state: JointAVState
) -> torch.Tensor:
    schedule = (
        torch.as_tensor(schedule, device=state.video.device, dtype=torch.float32)
        .detach()
        .clone()
    )
    if schedule.ndim not in (1, 2) or schedule.shape[0] < 2:
        raise ValueError("u_schedule must have shape [N+1] or [N+1, B]")
    if schedule.ndim == 2 and schedule.shape[1] != state.video.shape[0]:
        raise ValueError("u_schedule batch size must match the AV state")
    if not bool(torch.isfinite(schedule).all()):
        raise ValueError("u_schedule must be finite")
    if not bool(((schedule >= 0) & (schedule <= 1)).all()):
        raise ValueError("u_schedule must lie in [0, 1]")
    if not bool((schedule[0] == 1).all()) or not bool((schedule[-1] == 0).all()):
        raise ValueError("u_schedule must start at pure noise 1 and terminate at 0")
    if not bool((schedule[:-1] > 0).all()) or not bool(
        (schedule[1:] <= schedule[:-1]).all()
    ):
        raise ValueError("u_schedule must be nonincreasing with no intermediate zero")
    return schedule


def _sigma_for_latent(sigma: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    if sigma.ndim == 0:
        return sigma
    return sigma.reshape((sigma.shape[0],) + (1,) * (latent.ndim - 1))


def rollout_joint_av(
    velocity_fn: JointVelocity,
    initial_state: JointAVState,
    u_schedule: torch.Tensor | Sequence[float],
    *,
    generator: torch.Generator,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    with_grad: bool = False,
    last_velocity_fn: JointAuxiliaryVelocity | None = None,
) -> JointAVRollout:
    """Generate clean AV latents by re-noising clean predictions.

    ``velocity_fn(video, audio, t_video, t_audio)`` returns video/audio
    velocities with unchanged shapes. Each time is FP32, scalar for a shared
    schedule or [B] for a per-sample schedule. The callback must preserve its
    conditioning and own any conversion needed by the H3 execution engine.

    The incoming state is detached, including for N=1. With ``with_grad=True``
    only the last callback and its clean reconstruction retain a graph, even
    when the caller uses ``torch.no_grad``. D/evaluation use with_grad=False.
    All latent arithmetic stays FP32; the callback may compute at lower
    precision. An outer inference_mode is rejected for differentiable use.

    An optional last callback returns a third, auxiliary video velocity from
    the same trunk call. It does not drive sampling or increase NFE. The result
    retains the actual last re-noising draw for auxiliary endpoint supervision.
    """
    _validate_shift(video_shift)
    _validate_shift(audio_shift)
    if with_grad and torch.is_inference_mode_enabled():
        raise RuntimeError(
            "differentiable rollout cannot run inside torch.inference_mode"
        )
    video, audio = initial_state.video, initial_state.audio
    if video.ndim < 2 or audio.ndim < 2 or video.numel() == 0 or audio.numel() == 0:
        raise ValueError(
            "joint AV rollout requires nonempty batched video and audio latents"
        )
    if video.shape[0] != audio.shape[0] or video.device != audio.device:
        raise ValueError("joint AV states must have matching batch sizes and devices")
    if not video.is_floating_point() or not audio.is_floating_point():
        raise ValueError("joint AV latents must be floating point")
    state = JointAVState(video=video.detach().float(), audio=audio.detach().float())
    final_noise = state
    schedule = _validated_schedule(u_schedule, state)
    video_sigmas = shifted_sigma(schedule, video_shift)
    audio_sigmas = shifted_sigma(schedule, audio_shift)
    num_steps = schedule.shape[0] - 1

    for step in range(num_steps):
        is_last = step == num_steps - 1
        sigma_video, sigma_audio = video_sigmas[step], audio_sigmas[step]
        grad_context = torch.enable_grad if with_grad and is_last else torch.no_grad
        with grad_context():
            auxiliary_video = None
            auxiliary_audio = None
            if is_last and last_velocity_fn is not None:
                outputs = last_velocity_fn(
                    state.video, state.audio, 1.0 - sigma_video, 1.0 - sigma_audio
                )
                if len(outputs) not in (3, 4):
                    raise ValueError("final callback must return three or four velocities")
                velocity_video, velocity_audio, auxiliary_video = outputs[:3]
                if len(outputs) == 4:
                    auxiliary_audio = outputs[3]
                    if (not isinstance(auxiliary_audio, torch.Tensor)
                        or auxiliary_audio.shape != state.audio.shape
                        or auxiliary_audio.device != state.audio.device
                        or not auxiliary_audio.is_floating_point()):
                        raise ValueError("auxiliary audio must preserve latent shape and device")
                if (not isinstance(auxiliary_video, torch.Tensor)
                    or auxiliary_video.shape != state.video.shape
                    or auxiliary_video.device != state.video.device
                    or not auxiliary_video.is_floating_point()):
                    raise ValueError("auxiliary video velocity must preserve latent shape and device")
            else:
                velocity_video, velocity_audio = velocity_fn(
                    state.video, state.audio, 1.0 - sigma_video, 1.0 - sigma_audio
                )
            for velocity, latent in (
                (velocity_video, state.video),
                (velocity_audio, state.audio),
            ):
                if velocity.shape != latent.shape or velocity.device != latent.device:
                    raise ValueError(
                        "joint velocity must preserve each latent shape and device"
                    )
                if not velocity.is_floating_point():
                    raise ValueError("joint velocity must be floating point")
            clean = JointAVState(
                video=state.video
                + _sigma_for_latent(sigma_video, state.video) * velocity_video.float(),
                audio=state.audio
                + _sigma_for_latent(sigma_audio, state.audio) * velocity_audio.float(),
            )
        if is_last:
            return JointAVRollout(
                state=clean, nfe=step + 1, u_schedule=schedule,
                final_noise=final_noise, auxiliary_video_velocity=auxiliary_video,
                auxiliary_audio_velocity=auxiliary_audio,
            )
        with torch.no_grad():
            noise = sample_initial_state(
                clean.video.shape,
                clean.audio.shape,
                generator=generator,
                device=clean.video.device,
            )
            final_noise = noise
            next_video = _sigma_for_latent(video_sigmas[step + 1], clean.video)
            next_audio = _sigma_for_latent(audio_sigmas[step + 1], clean.audio)
            state = JointAVState(
                video=(1.0 - next_video) * clean.video.detach()
                + next_video * noise.video,
                audio=(1.0 - next_audio) * clean.audio.detach()
                + next_audio * noise.audio,
            )

    raise AssertionError("validated rollout schedule did not contain a step")
