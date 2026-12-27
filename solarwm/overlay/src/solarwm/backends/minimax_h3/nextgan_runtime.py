"""Stage0.5-initialized causal/four-step SGF with frozen R and NextGAN2 objectives."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import replace

import torch

from solarwm.errors import BackendContractError

from ._nextgan.nextgan.types import PotentialCondition
from ._nextgan.nextgan2.objectives import generator_objective, tracker_objective
from ._nextgan.nextgan2.tracker import fixed_tracker
from .distributed import get_sp_size
from .nextgan_config import checkpoint_weight_identity, resolve_nextgan_options
from .nextgan_features import H3TeacherFeatures
from .nextgan_tracker import H3NextGANTracker
from .runtime import H3TrainingRuntime, _base_model_load_receipt
from .sgf_rollout import h3_sgf_replay
from .stage2 import H3SGFCore
from .stage2_runtime import H3SGFTrainingRuntime, run_sgf_training


class TrackerState:
    """Adapter to the transactional role lifecycle; includes SN buffers, not just parameters."""

    def __init__(self, tracker):
        self.model = tracker
        self.parameter_by_key = OrderedDict(tracker.named_parameters())
        self.parameters = tuple(self.parameter_by_key.values())

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, values, *, broadcast=False):
        if broadcast:
            raise ValueError("tracker restore uses a byte-verified shared checkpoint")
        current = self.model.state_dict()
        if set(values) != set(current) or any(
            current[k].shape != values[k].shape or current[k].dtype != values[k].dtype
            for k in current
        ):
            raise BackendContractError("NextGAN2 tracker state descriptors differ")
        self.model.load_state_dict(values, strict=True)


def paired_update(
    *,
    student,
    tracker,
    features,
    batch,
    inputs,
    rollout,
    optimizer_g,
    optimizer_t,
    finish_g,
    finish_t,
    loss_weight,
    reuse_fake_features=True,
):
    """One T-before-G pair, sharing the deterministic student/frozen-R graph.

    T receives detached features; only the subsequent G objective traverses R
    and the replay. Construct G's tracker forward AFTER finish_t, so it sees
    the updated tracker and never holds a stale tracker parameter graph.
    The reference two-replay execution remains available for A/B checks.
    """
    condition = PotentialCondition(inputs.prompt.detach().float())
    with (
        torch.set_grad_enabled(reuse_fake_features),
        torch.profiler.record_function("nextgan/replay"),
    ):
        fake = h3_sgf_replay(student=student, inputs=inputs, rollout=rollout)[:, :, :47]
    with torch.no_grad():
        real = batch.target_latents.unsqueeze(0).to(fake.device, torch.float32)
        noise = features.noise(real)
        with torch.profiler.record_function("nextgan/real_R"):
            real_features = features(real, inputs, noise=noise).detach()
    with (
        torch.set_grad_enabled(reuse_fake_features),
        torch.profiler.record_function("nextgan/fake_R"),
    ):
        fake_features = features(fake, inputs, noise=noise)
    optimizer_t.zero_grad(set_to_none=True)
    tracker_result = tracker_objective(
        tracker,
        real_features,
        fake_features.detach(),
        condition,
        loss_weight=loss_weight,
        audio_loss_weight=0.0,
    )
    (tracker_result.loss / get_sp_size()).backward()
    norm_t = finish_t()
    if not reuse_fake_features:
        del fake_features, fake

    optimizer_g.zero_grad(set_to_none=True)
    with fixed_tracker(tracker):
        if not reuse_fake_features:
            with torch.profiler.record_function("nextgan/replay"):
                fake = h3_sgf_replay(student=student, inputs=inputs, rollout=rollout)[:, :, :47]
            with torch.profiler.record_function("nextgan/fake_R"):
                fake_features = features(fake, inputs, noise=noise)
        # Frozen R weights retain dR/d(fake); fixed_tracker retains dT/d(features).
        generator_result = generator_objective(
            tracker,
            real_features,
            fake_features,
            condition,
            loss_weight=loss_weight,
            audio_loss_weight=0.0,
        )
        (generator_result.loss / get_sp_size()).backward()
    norm_g = finish_g()
    return {
        **{k: float(v.detach()) for k, v in tracker_result.metrics.items()},
        **{k: float(v.detach()) for k, v in generator_result.metrics.items()},
        "student_grad_norm": norm_g,
        "tracker_grad_norm": norm_t,
    }


class H3NextGANTrainingRuntime(H3TrainingRuntime):
    _finish_update = H3SGFTrainingRuntime._finish_update
    _student_ema_update = H3SGFTrainingRuntime._student_ema_update

    def save_checkpoint(self, step: int) -> str:
        self.torch.cuda.synchronize(self.device)
        self.torch.cuda.empty_cache()
        return super().save_checkpoint(step)

    def _make_core(self):
        return H3SGFCore(self.model, self.silence, self.device)

    def __init__(self, config):
        super().__init__(config, defer_resume=True)
        from .fsdp import wrap_h3_fsdp
        from .lora import inject_h3_lora
        from .optional import load_transformer
        from .weights import load_initial_weights

        options = resolve_nextgan_options(self.train_cfg["nextgan2"])
        self.options = options
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(self.device)
        try:
            modules = load_transformer(self.model_cfg, device=self.device)
            modules.transformer.requires_grad_(False)
            hidden_dim = modules.transformer.proj_in.out_features
            condition_dim = next(
                m.in_features
                for m in modules.transformer.context_embedder.modules()
                if isinstance(m, torch.nn.Linear)
            )
            representation, lora = inject_h3_lora(
                modules.transformer,
                self.model_cfg["adapter"],
                base_identity=_base_model_load_receipt(self.model_cfg, modules.transformer),
            )
            # Checkpoint R activations for fake-input backward, despite frozen R parameters.
            self.teacher = wrap_h3_fsdp(
                representation,
                local_rank=self.topology.local_rank,
                transformer_block_cls=modules.transformer_block_cls,
                fp32_units=modules.fp32_fsdp_units,
                ignored_parameters=lora.parameters,
                activation_checkpointing=True,
                frozen_base_shard_size=8,
            )
            spec = self.checkpoint_cfg["initialization"]["teacher"]
            teacher_id = load_initial_weights(spec, lora)
            self.teacher.requires_grad_(False).eval()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(config["data"]["seed"]))
                self.tracker = H3NextGANTracker(
                    feature_dim=hidden_dim * len(options["feature_layers"]),
                    condition_dim=condition_dim,
                    sequence_parallel=options["tracker_sequence_parallel"],
                    **{
                        k: options[k]
                        for k in (
                            "hidden_dim",
                            "depth",
                            "num_heads",
                            "mlp_dim",
                            "spectral_norm",
                            "max_sequence_length",
                        )
                    },
                ).to(self.device)
        finally:
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng, self.device)
        self.features = H3TeacherFeatures(self.teacher, options)
        state = TrackerState(self.tracker)
        optimizer = torch.optim.AdamW(
            state.parameters,
            lr=options["tracker_learning_rate"],
            betas=(0.0, 0.999),
            weight_decay=0.0,
        )
        self.extra_roles["tracker"] = {
            "model": self.tracker,
            "lora": state,
            "optimizer": optimizer,
            "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0),
        }
        self.contract = replace(
            self.contract,
            extras={
                **self.contract.extras,
                "initialization": {"student": self._weights_id, "teacher": teacher_id},
                "representation_weights": checkpoint_weight_identity(spec),
            },
        )
        self.model.eval()
        resume = str(self.checkpoint_cfg.get("resume_from") or "")
        if resume:
            self.load_checkpoint(resume)
        if self.student_step != self.global_step or self.ema is None:
            raise BackendContractError(
                "NextGAN2 requires one T/G pair per step and EMA from step zero"
            )

    def _verify_resume_checkpoint(self, path):
        verified = super()._verify_resume_checkpoint(path)
        state = torch.load(verified.path / "runtime.pt", map_location="cpu", weights_only=True)
        if state.get("student_step") != verified.step:
            raise BackendContractError("NextGAN2 checkpoint T/G update counts differ")
        return verified

    def train_outer_step(self):
        started = time.monotonic()
        batch = self._next_batch_collective()
        inputs = self.core.prepare_inputs(batch)
        # Start directly from the bidirectional FM model. Use the full four-step
        # result for both generated history and supervision, with no random exit.
        rollout = self.core.rollout(inputs, exit_index=3)
        role = self.extra_roles["tracker"]
        stats = paired_update(
            student=self.model,
            tracker=self.tracker,
            features=self.features,
            batch=batch,
            inputs=inputs,
            rollout=rollout,
            optimizer_g=self.optimizer,
            optimizer_t=role["optimizer"],
            loss_weight=self.options["loss_weight"],
            reuse_fake_features=self.options["reuse_fake_features"],
            finish_g=lambda: self._finish_update(
                self.model, self.lora, self.optimizer, self.scheduler
            ),
            finish_t=lambda: self._finish_update(
                self.tracker, role["lora"], role["optimizer"], role["scheduler"]
            ),
        )
        self.student_step += 1
        self._global_step += 1
        self._student_ema_update()
        stats.update(
            student_step=self.student_step,
            tracker_step=self.global_step,
            loss=stats["generator_loss"],
            compute_time_s=time.monotonic() - started,
            lr=float(self.optimizer.param_groups[0]["lr"]),
        )
        return stats


def run_nextgan_training(config):
    return run_sgf_training(config, runtime_factory=H3NextGANTrainingRuntime)
