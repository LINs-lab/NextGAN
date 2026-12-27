"""TBSM video configuration and representation-space scattering training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import torch
from torch import nn

from method.objectives.matcher_factory import build_matchers
from method.models.representation_base import (
    WanRepresentationConfig,
    WanRepresentationModel,
)
from method.training.trainer import TrainingClosure


@dataclass
class TBSMVideoConfig(WanRepresentationConfig):
    """Configuration for the TBSM method; shared fields retain their defaults."""



class TBSMVideoModel(WanRepresentationModel):
    """Wan LoRA student with representation-space three-body scattering."""

    def _build_representation_fields(
        self, config: Any, device: torch.device
    ) -> nn.ModuleList:
        return build_matchers(config.matchers, device)



    def _compute_step(
        self, data_batch: dict[str, Any], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Return metrics and separate generator/tracker losses for one batch."""
        real_latents, condition, uncondition, text_embeddings, text_mask = (
            self._prepare_conditioned_batch(data_batch)
        )
        initial_noise = self._synchronized_randn_like(real_latents)
        simulation_steps = self._simulation_steps(iteration)
        generated_latents, trajectory = self.backward_simulation(
            condition,
            uncondition,
            real_latents.size(),
            simulation_steps,
            with_grad=True,
            initial_noise=initial_noise,
            initial_noise_is_synchronized=True,
            randomize_timesteps=True,
        )
        feature_kwargs = self._paired_feature_kwargs(real_latents)
        teacher_context = self._project_teacher_context(text_embeddings)
        # Real/reference features are targets; generated features retain the
        # input gradient through the frozen teacher to the student rollout.
        real_features = self._represent_conditioned(
            real_latents, text_embeddings, requires_grad=False,
            projected_context=teacher_context, **feature_kwargs,
        )
        generated_features = self._represent_conditioned(
            generated_latents, text_embeddings, requires_grad=True,
            projected_context=teacher_context, **feature_kwargs,
        )
        reference_features = None
        if any(matcher.lam > 0 for matcher in self.representation_fields):
            # Reference repulsion needs an independent no-grad sample on the
            # same trajectory. Skip it when every field disables repulsion.
            reference_noise = self._synchronized_randn_like(initial_noise)
            reference_latents, _ = self.backward_simulation(
                condition,
                uncondition,
                real_latents.size(),
                simulation_steps,
                with_grad=False,
                initial_noise=reference_noise,
                initial_noise_is_synchronized=True,
                trajectory=trajectory,
            )
            reference_features = self._represent_conditioned(
                reference_latents, text_embeddings, requires_grad=False,
                projected_context=teacher_context, **feature_kwargs,
            )
        generator_loss = generated_features[0].new_zeros(())
        tracker_loss = generated_features[0].new_zeros(())
        metrics: dict[str, torch.Tensor] = {}
        token_grids = self._representation_grids(real_latents)
        # Each CP rank holds identical gathered features. Match interpolation
        # randomness as well, so all ranks differentiate the same objective.
        interpolation_generator = self._generator(
            real_latents.device, self._synchronized_seed(real_latents.device)
        )
        # Trackers use the initial (noise-side) Wan timestep, matching the
        # GAN contract and ImageNet's fixed t=1 convention.  Pass the raw
        # scheduler scale explicitly; TextConditionedTracker no longer hides
        # a *1000 conversion internally.
        tracker_time = trajectory[0].squeeze(1).to(dtype=real_latents.dtype)
        for index, matcher in enumerate(self.representation_fields):
            token_grid = token_grids[index]
            # A field without reference repulsion ignores this argument; use
            # detached generated tokens without keeping a second student graph.
            reference_tokens = (
                reference_features[index]
                if matcher.lam > 0 and reference_features is not None
                else generated_features[index].detach()
            )
            (
                field_generator_loss, field_tracker_loss, field_metrics
            ) = matcher.compute_loss(
                real_features[index],
                generated_features[index],
                reference_tokens,
                text_embeddings,
                tracker_time,
                token_grid_shape=token_grid,
                text_mask=text_mask,
                generator=interpolation_generator,
            )
            generator_loss = generator_loss + field_generator_loss
            tracker_loss = tracker_loss + field_tracker_loss
            suffix = (
                f"_{index}" if len(self.representation_fields) > 1 else ""
            )
            metrics.update(
                {
                    f"{key}{suffix}": metric_value.detach()
                    for key, metric_value in field_metrics.items()
                }
            )
        return metrics, generator_loss, tracker_loss

    def training_step_closures(
        self, data_batch: dict[str, Any], iteration: int, *, grad_accum_iter: int = 0
    ) -> Iterator[TrainingClosure]:
        def tbsm_closure() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
            metrics, generator_loss, tracker_loss = self._compute_step(
                data_batch, iteration
            )
            return metrics, generator_loss + tracker_loss

        # VideoTrainer synchronizes only the final closure's backward. TBSM's
        # detach boundaries isolate net and tracker gradients, so a single
        # closure safely drives both optimizers and synchronizes both FSDP trees.
        yield TrainingClosure("tbsm", tbsm_closure, sync_backward=True)
