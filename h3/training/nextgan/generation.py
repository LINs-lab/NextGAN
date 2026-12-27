"""H3 generator rollout shared by training and inference."""

import math
from dataclasses import replace

import torch

from .representation import (
    build_h3_forward_kwargs,
    representation_times,
    resolve_modality_mode,
)
from .rollout import (
    fixed_u_schedule,
    rollout_joint_av,
    sample_initial_state,
    sample_training_u_schedule,
)
from .types import JointAVState


def validate_v_head_options(options):
    from .modality_reduction import validate_audio_weight

    validate_audio_weight(options.get("audio_loss_weight", 1.0))
    representation_times(options)
    if type(options.get("v_head_joint_av", True)) is not bool:
        raise ValueError("v_head_joint_av must be boolean")
    enabled = options.get("v_head_enabled", False)
    beta = options.get("v_loss_beta", 0.0)
    if type(enabled) is not bool:
        raise ValueError("v_head_enabled must be boolean")
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta):
        raise ValueError("v_loss_beta must be finite")
    if (enabled and not 0 < beta <= 1) or (not enabled and beta != 0):
        raise ValueError("v-head requires 0 < v_loss_beta <= 1; disabled v-head requires beta=0")


def generate(
    model,
    batch,
    *,
    generator,
    schedule_generator,
    options,
    extras,
    num_steps,
    with_grad,
):
    condition_t = float(extras.get("keyframe_noise_aug", 0.999))
    modality_mode = resolve_modality_mode(options)
    video_only = modality_mode == "video_only_placeholder"
    device = batch["target_video_rows"].device
    initial = sample_initial_state(
        batch["target_video_rows"].shape,
        batch["target_audio_rows"].shape,
        generator=generator,
        device=device,
    )
    if video_only:
        initial = JointAVState(initial.video, torch.zeros_like(initial.audio))
    video_shift = float(extras.get("video_flow_shift", 12.0))
    if options.get("random_schedule", True):
        schedule = sample_training_u_schedule(
            num_steps,
            generator=schedule_generator,
            device=device,
            video_shift=video_shift,
            batch_size=1,
        )
    else:
        schedule = fixed_u_schedule(num_steps, video_shift=video_shift, device=device)

    from fl2va.model import target_outputs as extract_target_outputs

    def velocity(video, audio, tv, ta, *, auxiliary=False):
        kwargs = build_h3_forward_kwargs(
            batch, video, audio, tv, ta, condition_t, modality_mode=modality_mode
        )
        output = model.transformer(
            **kwargs,
            adapter_mode="student",
            **({"return_auxiliary_video": True} if auxiliary else {}),
        )
        target_video, target_audio = extract_target_outputs(output, batch)
        prediction = (target_video, torch.zeros_like(audio) if video_only else target_audio)
        if auxiliary:
            if output.auxiliary_video_sample is None:
                raise RuntimeError("enabled v-head did not return its video velocity")
            auxiliary_video, auxiliary_audio = extract_target_outputs(output, batch, auxiliary=True)
            if options.get("v_head_joint_av", True):
                if output.auxiliary_audio_sample is None:
                    raise RuntimeError("joint auxiliary head did not return audio velocity")
                return (*prediction, auxiliary_video, auxiliary_audio)
            return (*prediction, auxiliary_video)
        return prediction

    def last_velocity(video, audio, tv, ta):
        return velocity(video, audio, tv, ta, auxiliary=True)

    result = rollout_joint_av(
        velocity,
        initial,
        schedule,
        generator=generator,
        video_shift=video_shift,
        audio_shift=float(extras.get("audio_flow_shift", 3.0)),
        with_grad=with_grad,
        last_velocity_fn=last_velocity if with_grad and options.get("v_head_enabled", False) else None,
    )
    if video_only:
        result = replace(
            result,
            state=JointAVState(result.state.video, torch.zeros_like(result.state.audio)),
        )
    return result
