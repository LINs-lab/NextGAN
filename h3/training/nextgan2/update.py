"""One ordered generator or tracker update in the FL2VA recipe."""

from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch

from nextgan.representation import (
    build_representation_inputs,
    extract_joint_features,
    options_for_batch,
    representation_layers,
    sample_representation_times,
)
from nextgan.types import PotentialCondition
from nextgan.vhead_objectives import rollout_v_head_objective

from .objectives import generator_objective, tracker_objective


@dataclass
class StepOutput:
    loss: torch.Tensor
    metrics: dict
    metadata: dict


def nextgan2_step(model, batch, step, context, *, phase, extras, seed):
    options = extras["nextgan2"]
    if phase not in {"critic", "generator"}:
        raise ValueError("nextGAN2 phase must be critic or generator")
    count = options["critic_updates"]
    expected_t = step if phase == "critic" else step + 1
    if int(model.d_updates) != expected_t or int(model.g_updates) != step // count:
        raise RuntimeError("nextGAN2 counters disagree with the T-before-G schedule")
    from nextgan.shared_rollout import prepare_training_rollout

    batch, sampled, rng, condition_t, rollout_metrics = prepare_training_rollout(
        model, batch, step, context, phase=phase, extras=extras, seed=seed, method="nextgan2"
    )
    options = options_for_batch(options, batch)
    modality_mode = options["modality_mode"]
    require_audio = modality_mode == "joint_av"
    shared = bool(rollout_metrics["shared_rollout"])
    n_steps = rollout_metrics["rollout_steps"]
    feature_times_pair = None
    if options.get("representation_pair_noise", False):
        feature_times_pair = sample_representation_times(options, sampled.state.video.device, rng(7))
    feature_kwargs = {"feature_times": feature_times_pair} if feature_times_pair is not None else {}
    with nullcontext() if phase == "generator" else torch.no_grad():
        fake_inputs, feature_times = build_representation_inputs(
            batch,
            sampled.state.video,
            sampled.state.audio,
            options,
            condition_t,
            generator=rng(5),
            **feature_kwargs,
        )
        fake = extract_joint_features(
            model.transformer,
            fake_inputs,
            batch=batch,
            layer=representation_layers(options),
            pool_grid=options["pool_grid"],
            spatial_pool=options["latent_feature_spatial_pool"],
            max_tokens=options["max_sequence_length"],
            require_audio=require_audio,
            normalize=False,
        )
    # A fresh generator with the same seed replays both modality noise draws
    # for the real endpoint. Each phase/DP batch still gets fresh paired noise.
    # Noisy real R is not cached; fake R retains G input gradients.
    from nextgan.shared_representation import real_training_features

    real, real_metrics = real_training_features(
        model,
        batch,
        step,
        phase=phase,
        method="nextgan2",
        options=options,
        condition_t=condition_t,
        normalize=False,
        generator_needs_real=True,
        generator=rng(5 if feature_times_pair is not None else 6),
        **feature_kwargs,
    )
    condition = PotentialCondition(batch["prompt_embeds"].detach().float())
    objective = tracker_objective if phase == "critic" else generator_objective
    with torch.autocast(device_type=context.device.type, enabled=False, cache_enabled=False):
        result = objective(
            model.tracker,
            real,
            fake,
            condition,
            generator=rng(4),
            loss_weight=options["loss_weight"],
            normalize_v=options["normalize_v"],
            audio_loss_weight=options["audio_loss_weight"],
        )
        if phase == "generator" and options["v_head_enabled"]:
            if sampled.final_noise is None or sampled.auxiliary_video_velocity is None:
                raise RuntimeError("nextGAN2 v-head requires final rollout velocity/noise")
            auxiliary = rollout_v_head_objective(sampled, batch, options, result.loss)
            result = replace(
                auxiliary,
                metrics={**result.metrics, **auxiliary.metrics, "generator_loss": auxiliary.loss.detach()},
            )
    metrics = {
        **result.metrics,
        "nfe": sampled.nfe,
        "feature_tokens": fake.tokens.shape[1],
        "feature_layers_count": len(representation_layers(options)),
        "feature_channels": fake.tokens.shape[-1],
        "feature_tokens_video": (fake.metadata.expanded(fake.tokens).modality_ids == 0).sum(1).float().mean(),
        "feature_tokens_audio": (fake.metadata.expanded(fake.tokens).modality_ids == 1).sum(1).float().mean(),
        "representation_time_video": feature_times[0],
        "representation_time_audio": feature_times[1],
        "representation_noise_enabled": int(options["representation_noise_enabled"]),
        "tracker_sequence_tokens": fake.tokens.shape[1] + batch["prompt_embeds"].shape[1],
        **rollout_metrics,
        **real_metrics,
        **({"data_source_index": int(batch["h3_source"]["index"])} if "h3_source" in batch else {}),
        "d_updates": step + 1,
        "g_updates": (step + 1) // count,
        "normalize_v": int(options["normalize_v"]),
        "audio_supervised": int(require_audio),
    }
    if phase == "generator" and options.get("v_head_enabled", False):
        for modality, auxiliary in (
            ("video", sampled.auxiliary_video_velocity),
            ("audio", sampled.auxiliary_audio_velocity),
        ):
            if auxiliary is not None and auxiliary.requires_grad:
                key = f"auxiliary_grad_rms_{modality}"
                metrics[key] = 0.0

                def observe_aux(gradient, _key=key):
                    metrics[_key] = gradient.detach().float().square().mean().sqrt()

                auxiliary.register_hook(observe_aux)
    if phase == "generator":
        for name, latent in (
            ("video", sampled.state.video),
            ("audio", sampled.state.audio),
        ):
            if name == "audio" and not require_audio:
                continue
            if not latent.requires_grad:
                raise RuntimeError(f"nextGAN2 G {name} output has no gradient graph")
            key = f"output_latent_grad_rms_{name}"
            metrics[key] = float("nan")

            def observe(gradient, *, metric=key):
                metrics[metric] = gradient.detach().float().square().mean().sqrt()

            latent.register_hook(observe)
    return StepOutput(
        loss=result.loss,
        metrics=metrics,
        metadata={
            "method": "nextgan2",
            "sample_id": batch.get("sample_id"),
            "phase": phase,
            "shared_rollout": shared,
            "rollout_steps": n_steps,
            "modality_mode": modality_mode,
            "audio_supervised": require_audio,
            **({"h3_source": dict(batch["h3_source"])} if "h3_source" in batch else {}),
            "generator_tracker_query": "interpolation",
            "alpha_hidden": True,
        },
    )
