"""Shared conditioned back-simulation for all phased H3 GAN objectives."""
import torch


from .representation import options_for_batch, prepare_modality_batch


def training_rollout_steps(options, step):
    maximum = int(options.get("num_steps", 4))
    count = int(options.get("critic_updates", 5))
    return (step // count) % (maximum or 4) + 1 if options.get("share_rollout", True) or not maximum else maximum


def prepare_training_rollout(model, batch, step, context, *, phase, extras, seed, method):
    # Import lazily so all methods and test/instrumentation hooks use one generator.
    from .generation import generate
    from fl2va.model import prepare_condition
    make_step_generator = context.make_generator

    options = extras[method]
    critic_updates = int(options.get("critic_updates", 5))
    shared = options.get("share_rollout", True)
    n_steps = training_rollout_steps(options, step)
    phase_seed = seed + (1009 if phase == "critic" else 2003)
    phase_seed += context.parallel_state.dp_rank * 104729
    def rng(salt):
        return make_step_generator(phase_seed + salt, step, context.device)
    condition_t = float(extras.get("keyframe_noise_aug", 0.999))
    pending = getattr(model, "_shared_training_rollout", None)
    if phase == "critic":
        from .shared_representation import ensure_real_features_consumed
        ensure_real_features_consumed(model)
    if shared and phase == "generator":
        if pending is None or pending[:2] != (method, step):
            raise RuntimeError("missing shared H3 rollout for this D/G cycle")
        _, _, paired_batch, sampled = pending
        if (batch.get("h3_source") is not None or paired_batch.get("h3_source") is not None) and (
            batch.get("h3_source") != paired_batch.get("h3_source")
            or batch.get("sample_id") != paired_batch.get("sample_id")
        ):
            raise RuntimeError("shared H3 T/G cycle cannot switch data source or sample")
        batch = paired_batch
        del model._shared_training_rollout
    else:
        if pending is not None:
            raise RuntimeError("previous shared H3 rollout was not consumed")
        options = options_for_batch(options, batch)
        batch = prepare_modality_batch(batch, modality_mode=options.get("modality_mode", "joint_av"))
        batch = prepare_condition(batch, generator=rng(1), condition_t=condition_t,
                                  patch_size=tuple(model.transformer.config.patch_size))
        generator_active = (step + 1) % critic_updates == 0
        with_grad = phase == "generator" or (shared and generator_active)
        with torch.enable_grad() if with_grad else torch.no_grad():
            sampled = generate(model, batch, generator=rng(2), schedule_generator=rng(3),
                options=options, extras=extras, num_steps=n_steps, with_grad=with_grad)
        if shared and generator_active:
            model._shared_training_rollout = (method, step, batch, sampled)
    return batch, sampled, rng, condition_t, {
        "rollout_steps": n_steps,
        "rollout_nfe": 0 if shared and phase == "generator" else sampled.nfe,
        "shared_rollout": int(shared),
    }


def ensure_rollout_consumed(model):
    if getattr(model, "_shared_training_rollout", None) is not None:
        raise ValueError("checkpoint boundary contains an unconsumed shared rollout")
    from .shared_representation import ensure_real_features_consumed
    ensure_real_features_consumed(model)
