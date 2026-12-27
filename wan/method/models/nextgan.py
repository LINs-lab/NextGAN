"""Representation-space conditional GAN training for Wan video generators.

The trainer selects one D or G closure per fresh microbatch. Batch preparation
runs the student rollout and frozen representors; the selected loss then trains
either representation trackers (D) or the LoRA student (G).
Token fields follow representor order and use [batch, tokens, features] layout.
With tracker context parallelism enabled, each tracker consumes a local shard
of the global grid.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from third_party.imaginaire.lazy_config import LazyDict
from method.objectives.discriminator_factory import build_discriminators
from method.objectives.parameter_ema import TrainableParameterEMA
from method.objectives.tracker import (
    RecomputeGeneratorEnergyFunction,
    RecomputeNextGANFunction,
    _freeze_spectral_norm_updates,
    trim_trailing_masked_text,
)
from method.backbones.lora import LoRAConfig
from method.models.representation_base import WanRepresentationModel
from method.runtime.latent_features import pool_latent_features
from method.training.trainer import OptimizerClosure
from method.runtime.cp_ops import (
    context_parallel_mean as _context_parallel_mean,
    sum_context_parallel_gradients,
)

_TRACKER_GRAD_BUCKET_BYTES = 64 * 1024 * 1024


def _token_shard(value: torch.Tensor, parts: int, index: int) -> torch.Tensor:
    """Select an equal CP token shard, padding only the global token suffix."""
    padding = (-value.shape[1]) % parts
    if padding:
        value = F.pad(value, (0, 0, 0, padding))
    shard = value.chunk(parts, dim=1)[index]
    return shard if shard.is_contiguous() else shard.contiguous()


def _require_positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _gradient_buckets(
    gradients: list[torch.Tensor], bucket_limit: int
) -> tuple[tuple[torch.Tensor, ...], ...]:
    """Group same-device/dtype gradients into bounded flat-buffer buckets."""
    pending: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    pending_bytes: dict[tuple[torch.device, torch.dtype], int] = {}
    buckets: list[tuple[torch.Tensor, ...]] = []
    for gradient in gradients:
        key = (gradient.device, gradient.dtype)
        current = pending.setdefault(key, [])
        current_bytes = pending_bytes.get(key, 0)
        gradient_bytes = gradient.numel() * gradient.element_size()
        if current and current_bytes + gradient_bytes > bucket_limit:
            buckets.append(tuple(current))
            current = []
            pending[key] = current
            current_bytes = 0
        current.append(gradient)
        pending_bytes[key] = current_bytes + gradient_bytes
    buckets.extend(tuple(bucket) for bucket in pending.values() if bucket)
    return tuple(buckets)


@dataclass
class GANVideoConfig:
    net: LazyDict
    tokenizer: LazyDict
    conditioner: LazyDict
    discriminators: list[dict[str, Any]]
    pretrained_dcp: str = ""
    unconditional_embedding_path: str = ""
    precision: str = "bfloat16"
    fsdp_shard_size: int = 1
    guidance_scale: float = 1.0
    # Spatial pooling applied to latent-DiT features immediately before the
    # representation trackers. Temporal resolution is intentionally preserved.
    latent_feature_spatial_pool: tuple[int, int] = (1, 1)
    input_latents_normalized: bool = True
    decoder_pipeline_stages: int = 1
    decoder_pipeline_temporal_chunk_size: int = 0
    decoder_pipeline_cuts: tuple[int, ...] | None = None
    decoder_pipeline_input_shape: tuple[int, int, int, int, int] | None = None
    loss_mode: str = "logistic"
    generator_ema_beta: float | None = None
    tracker_context_parallel: bool = False
    tracker_context_parallel_size: int | None = None
    critic_steps: int = 2
    max_simulation_steps: int = 4
    # RCM/TrigFlow rollout schedule.  GAN rollouts use this schedule for both
    # training and inference; the former optional discrete-scheduler path was
    # removed so timestep semantics stay identical across objectives.
    rcm_sigma_max: float = 80.0
    rcm_mid_timesteps: tuple[float, ...] = (1.3, 1.0, 0.6)
    # Log-normal p_D parameters used for randomized training rollouts.  Keep
    # these explicit (rather than relying on base-class fallbacks) so GAN and
    # TBSM expose the same RCM timestep contract and can be configured alike.
    rcm_train_time_mean: float = 0.0
    rcm_train_time_std: float = 1.6
    discriminator_lr: float = 5.0e-5
    discriminator_weight_decay: float = 0.0
    discriminator_betas: tuple[float, float] = (0.0, 0.99)
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    def __post_init__(self) -> None:
        if self.loss_mode not in {"logistic", "nextgan"}:
            raise ValueError(f"unknown loss_mode {self.loss_mode!r}")
        if not self.discriminators:
            raise ValueError("GAN requires a representation discriminator")
        _require_positive_integer("critic_steps", self.critic_steps)
        _require_positive_integer("max_simulation_steps", self.max_simulation_steps)
        if self.guidance_scale != 1.0 and not self.unconditional_embedding_path:
            raise ValueError(
                "configured guidance requires unconditional_embedding_path"
            )

        from method.models.representation_base import _validate_decoder_parallel_config

        _validate_decoder_parallel_config(self)


@contextmanager
def _freeze_parameters(module: nn.Module):
    parameters = tuple(module.parameters())
    states = tuple(parameter.requires_grad for parameter in parameters)
    for parameter in parameters:
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter, state in zip(parameters, states):
            parameter.requires_grad_(state)


@dataclass(frozen=True)
class _GeneratorState:
    """Inputs for one microbatch's G loss.

    ``graph_fake_tokens`` retain the requested G graph.
    ``token_grids`` describe the global grids after pooling, even when token
    tensors hold local shards.
    """

    graph_fake_tokens: tuple[torch.Tensor, ...]
    tracker_time: torch.Tensor
    text_embeddings: torch.Tensor
    text_mask: torch.Tensor | None
    token_grids: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class _DiscriminatorBatchState:
    """Detached D token views plus the corresponding microbatch's G state."""

    normalized_real_tokens: tuple[torch.Tensor, ...]
    detached_fake_tokens: tuple[torch.Tensor, ...]
    tracker_time: torch.Tensor
    generator_state: _GeneratorState


class GANVideoModel(WanRepresentationModel):
    """Wan LoRA student trained against text-conditioned representation energies."""

    config: GANVideoConfig
    representation_module_name = "discriminators"
    auxiliary_optimizer_name = "discriminator"
    # Validate all phase owners before the first D forward, not only active D.
    training_optimizer_keys = ("discriminator", "net")
    # NextGAN double backward is incompatible with tracker parameter DTensors.
    # Tracker parameters are small; replicate and explicitly synchronize them.
    shard_representation_trackers = False

    def __init__(self, config: GANVideoConfig):
        super().__init__(config)
        beta = getattr(config, "generator_ema_beta", None)
        if beta is not None:
            self.generator_ema = TrainableParameterEMA(self.net, beta)
        self._pending_tracker_reductions = []
        self._tracker_grad_buffer_pool = {}
        self._trainer_grad_accum_iter = 1

    def on_train_start(self, memory_format=torch.preserve_format):
        super().on_train_start(memory_format)
        if hasattr(self, "generator_ema"):
            # Initialize after the training precision cast and before DCP restore.
            self.generator_ema.reset(self.net)

    def on_before_zero_grad(self, optimizer, scheduler, iteration):
        super().on_before_zero_grad(optimizer, scheduler, iteration)
        if hasattr(self, "generator_ema") and optimizer is self.optimizer_dict["net"]:
            self.generator_ema.update(self.net)
            if iteration == 0 and (not dist.is_initialized() or dist.get_rank() == 0):
                from third_party.imaginaire.utils import log

                log.info(f"Generator EMA updates={self.generator_ema.updates.item()} beta={self.generator_ema.beta}")

    def _sampling_weights(self, with_grad=False):
        if not self.training and not with_grad and hasattr(self, "generator_ema"):
            return self.generator_ema.use_weights(self.net)
        return nullcontext()

    def backward_simulation(self, condition, uncondition, x_B_C_T_H_W_size, n_steps, with_grad=False, **kwargs):
        with self._sampling_weights(with_grad):
            return super().backward_simulation(
                condition, uncondition, x_B_C_T_H_W_size, n_steps, with_grad, **kwargs
            )

    @torch.inference_mode()
    def forward(self, *args, **kwargs):
        with self._sampling_weights():
            return super().forward(*args, **kwargs)

    def set_gradient_accumulation_steps(self, steps: int) -> None:
        _require_positive_integer("gradient_accumulation_steps", steps)
        self._trainer_grad_accum_iter = steps

    def training_iteration_microbatches(self) -> int:
        """K D updates, then one G update; each consumes A fresh microbatches."""
        return (self.config.critic_steps + 1) * self._trainer_grad_accum_iter


    def _auxiliary_optimizer_class(self):
        try:
            from method.runtime.fused_adam_dtensor import FusedAdam
        except ModuleNotFoundError as exc:
            if exc.name not in {"transformer_engine", "transformer_engine_torch"}:
                raise
            from torch.optim import AdamW

            return AdamW
        return FusedAdam

    def _build_representation_fields(
        self, config: GANVideoConfig, device: torch.device
    ) -> nn.ModuleList:
        return build_discriminators(
            config.discriminators,
            device,
            loss_mode=config.loss_mode,
        )

    def _auxiliary_optimizer_kwargs(self) -> dict[str, Any]:
        return {
            "lr": self.config.discriminator_lr,
            "weight_decay": self.config.discriminator_weight_decay,
            "betas": self.config.discriminator_betas,
        }

    def _initialize_trackers(self) -> None:
        super()._initialize_trackers()
        for discriminator in self.representation_fields:
            self._synchronize_replicated_tracker_state(discriminator.tracker)

    @staticmethod
    @torch.no_grad()
    def _synchronize_replicated_tracker_state(tracker: nn.Module) -> None:
        """Give every replicated tracker the same parameters and buffers."""
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        for tensor in (*tracker.parameters(), *tracker.buffers()):
            dist.broadcast(tensor, src=0, group=dist.group.WORLD)

    def _configure_context_parallel(self) -> None:
        super()._configure_context_parallel()
        group = self._tracker_context_parallel_group()
        if dist.is_initialized() and dist.get_world_size() > 1:
            # Some decoder pipeline groups finish before others.  Launching a
            # GPU WORLD all-reduce from an early group can then occupy NCCL
            # while a late group still needs decoder P2P, creating a circular
            # wait.  Align on a CPU-only communicator before tracker gradient
            # synchronization so no global NCCL work is submitted early.
            barrier_group = dist.new_group(
                ranks=list(range(dist.get_world_size())),
                backend="gloo",
            )
            object.__setattr__(
                self, "_tracker_grad_sync_barrier_group", barrier_group
            )
        for discriminator in self.representation_fields:
            tracker = discriminator.tracker
            tracker.set_context_parallel_group(group)
            if dist.is_initialized() and dist.get_world_size() > 1:
                tracker._replicated_grad_parameters = tuple(
                    parameter
                    for parameter in tracker.parameters()
                    if parameter.requires_grad
                )

    @torch.no_grad()
    def on_after_backward(
        self,
        iteration: int = 0,
        optimizer_key: str | None = None,
        sync_gradients: bool = True,
    ) -> None:
        """Coalesce replicated tracker gradient reductions after each backward."""
        super().on_after_backward(
            iteration,
            optimizer_key=optimizer_key,
            sync_gradients=sync_gradients,
        )
        if optimizer_key is not None and optimizer_key != self.auxiliary_optimizer_name:
            return
        if not sync_gradients:
            return
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        world_size = dist.get_world_size()
        gradients: list[torch.Tensor] = []
        for discriminator in self.representation_fields:
            tracker = discriminator.tracker
            parameters = getattr(tracker, "_replicated_grad_parameters", ())
            for parameter in parameters:
                # Pipeline stages can legitimately produce no local gradient
                # for a replicated tracker parameter on a given rank. Every
                # rank must nevertheless participate in the same NCCL
                # collectives; materialize a zero gradient for missing entries
                # so bucket layouts are identical across the world.
                gradient = parameter.grad
                if gradient is None:
                    gradient = torch.zeros_like(parameter)
                    parameter.grad = gradient
                gradients.append(gradient)
        # Decoder pipeline ranks can finish their backward at different times,
        # so the legacy decoder-backed path still uses the CPU barrier before
        # submitting the WORLD NCCL reduction.  Latent-DiT runs disable the
        # decoder pipeline entirely and all ranks follow the same Wan/tracker graph;
        # skipping that barrier removes one host-side synchronization from
        # every discriminator microbatch without changing collective order.
        barrier_group = getattr(self, "_tracker_grad_sync_barrier_group", None)
        if barrier_group is not None and not self._uses_latent_representations():
            dist.barrier(group=barrier_group)
        if not gradients:
            return
        pending_reductions = self._pending_tracker_reductions
        buckets = _gradient_buckets(gradients, _TRACKER_GRAD_BUCKET_BYTES)
        buffer_pool = self._tracker_grad_buffer_pool
        for bucket in buckets:
            numel = sum(gradient.numel() for gradient in bucket)
            buffer_key = (bucket[0].device, bucket[0].dtype, numel)
            available = buffer_pool.setdefault(buffer_key, [])
            flat = available.pop() if available else bucket[0].new_empty(numel)
            offset = 0
            views = []
            for gradient in bucket:
                view = flat.narrow(0, offset, gradient.numel()).view_as(gradient)
                views.append(view)
                offset += gradient.numel()
            torch._foreach_copy_(views, bucket)
            # Launch the collective asynchronously. The optimizer-step hook
            # waits before consuming these gradients, allowing any remaining
            # callback/host work between backward and step to overlap with
            # tracker communication without changing the reduced values.
            work = dist.all_reduce(flat, group=dist.group.WORLD, async_op=True)
            if work is None:
                # Some process-group test doubles and synchronous backends do
                # not return a Work handle. Complete the copy immediately.
                flat.div_(world_size)
                torch._foreach_copy_(bucket, views)
                available.append(flat)
            else:
                pending_reductions.append(
                    (work, flat, bucket, views, world_size, buffer_key)
                )

    @torch.no_grad()
    def wait_for_pending_tracker_reductions(self) -> None:
        """Complete async tracker reductions before an optimizer consumes grads."""
        pending = self._pending_tracker_reductions
        self._pending_tracker_reductions = []
        buffer_pool = self._tracker_grad_buffer_pool
        for work, flat, bucket, views, world_size, buffer_key in pending:
            work.wait()
            flat.div_(world_size)
            torch._foreach_copy_(bucket, views)
            buffer_pool.setdefault(buffer_key, []).append(flat)

    def _tracker_context_parallel_group(self) -> dist.ProcessGroup | None:
        group = self.get_context_parallel_group()
        if (
            not self.config.tracker_context_parallel
            or group is None
            or dist.get_world_size(group) <= 1
        ):
            return None
        requested_size = self.config.tracker_context_parallel_size
        base_size = dist.get_world_size(group)
        if requested_size is None or requested_size == base_size:
            return group
        world_size = dist.get_world_size()
        if requested_size < 1 or world_size % requested_size:
            raise ValueError(
                "tracker_context_parallel_size must be a positive divisor of "
                f"world size {world_size}, got {requested_size!r}"
            )

        # A tracker group may intentionally be wider than Wan's CP group. In
        # latent-DiT training Wan stays CP=8 (its patch-token sequence is not
        # divisible by 16), while the gathered teacher tokens are repartitioned
        # over a global tracker CP=16 group. This halves tracker-local tokens
        # without changing the Wan forward or its output sequence.
        if requested_size > base_size:
            cache = getattr(self, "_tracker_context_parallel_subgroups", None)
            if cache is None:
                cache = {}
                for start in range(0, world_size, requested_size):
                    ranks = tuple(range(start, start + requested_size))
                    cache[ranks] = dist.new_group(ranks=list(ranks))
                object.__setattr__(self, "_tracker_context_parallel_subgroups", cache)
            global_rank = dist.get_rank()
            ranks = tuple(
                range(
                    (global_rank // requested_size) * requested_size,
                    (global_rank // requested_size + 1) * requested_size,
                )
            )
            return cache[ranks]

        cache = getattr(self, "_tracker_context_parallel_subgroups", None)
        if cache is None:
            local_cp_ranks = tuple(dist.get_process_group_ranks(group))
            memberships: list[tuple[int, ...] | None] = [None] * dist.get_world_size()
            dist.all_gather_object(memberships, local_cp_ranks)
            cp_groups = sorted(
                {tuple(ranks) for ranks in memberships if ranks is not None}
            )
            cache = {}
            for cp_ranks in cp_groups:
                for start in range(0, len(cp_ranks), requested_size):
                    ranks = tuple(cp_ranks[start : start + requested_size])
                    cache[ranks] = dist.new_group(ranks=list(ranks))
            object.__setattr__(self, "_tracker_context_parallel_subgroups", cache)

        global_rank = dist.get_rank()
        local_cp_ranks = tuple(dist.get_process_group_ranks(group))
        offset = local_cp_ranks.index(global_rank)
        start = (offset // requested_size) * requested_size
        ranks = tuple(local_cp_ranks[start : start + requested_size])
        return cache[ranks]

    def _token_grids_for_latents(
        self, clean: torch.Tensor
    ) -> tuple[tuple[int, int, int], ...]:
        video_meta = None
        grids = []
        for discriminator in self.representation_fields:
            representor = discriminator.representor
            if getattr(representor, "input_domain", "video") == "latent":
                grids.append(representor.token_grid_shape(clean))
                continue
            if video_meta is None:
                pixel_frames = self.tokenizer.get_pixel_num_frames(clean.shape[2])
                video_meta = clean.new_empty(clean.shape[0], 3, pixel_frames, 1, 1)
            grids.append(representor.token_grid_shape(video_meta))
        return tuple(grids)

    def _uses_latent_representations(self) -> bool:
        # Keep lightweight/legacy constructions usable.  A few callers (and
        # unit tests) instantiate GANVideoModel without running __init__ and
        # provide only the methods under test; in that case the configured
        # representation module may not exist yet.
        fields = getattr(self, self.representation_module_name, ())
        domains = {
            getattr(getattr(field, "representor", None), "input_domain", "video")
            for field in fields
        }
        if "latent" in domains and domains != {"latent"}:
            raise ValueError(
                "latent-DiT and video representors cannot be mixed in one GAN "
                "model yet; use separate representation fields/configurations"
            )
        return "latent" in domains

    def _pool_latent_tracker_features(
        self,
        features: tuple[torch.Tensor, ...],
        token_grids: tuple[tuple[int, int, int], ...],
    ) -> tuple[tuple[torch.Tensor, ...], tuple[tuple[int, int, int], ...]]:
        """Pool latent-DiT feature grids before tracker evaluation."""
        pooled, grids = pool_latent_features(
            features,
            token_grids,
            getattr(self.config, "latent_feature_spatial_pool", (1, 1)),
            require_full_grid=False,
        )
        # Pooling changes the source-token boundaries. The tracker repartitions
        # these full grids below; its shard may need source features whose graph
        # belongs to another Wan rank. Join shard VJPs before the local-slot
        # feature gather discards those off-rank contributions.
        if (
            tuple(getattr(self.config, "latent_feature_spatial_pool", (1, 1))) != (1, 1)
            and getattr(self.config, "tracker_context_parallel", False)
        ):
            group = getattr(getattr(self, "net", None), "_cp_group", None)
            tracker_group = self._tracker_context_parallel_group()
            if group is not None and tracker_group is not None:
                if dist.get_process_group_ranks(group) != dist.get_process_group_ranks(tracker_group):
                    raise ValueError("Pooled latent GAN fields require matching Wan and tracker CP groups")
                pooled = tuple(sum_context_parallel_gradients(value, group) for value in pooled)
        return pooled, grids

    def _prepare_gan_batch(
        self,
        data_batch: dict[str, Any],
        iteration: int,
        *,
        include_real: bool = True,
        with_generator_graph: bool = True,
    ) -> tuple[
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, ...],
        torch.Tensor,
        _GeneratorState,
    ]:
        """Prepare token fields and tracker conditioning for a fresh rollout.

        D requests real features and detached fake features; G skips real
        features and keeps the fake graph. Each training microbatch uses a
        fresh full rollout.
        Return (real tokens, detached fake tokens, tracker time, G state).
        """
        clean, condition, uncondition, text, text_mask = (
            self._prepare_conditioned_batch(data_batch)
        )

        rollout_seed = self._synchronized_seed(clean.device)
        noise_generator = self._generator(clean.device, rollout_seed)
        noise = torch.randn(
            clean.shape, device=clean.device, dtype=clean.dtype,
            generator=noise_generator,
        )
        simulation_steps = self._simulation_steps(iteration)
        fake, rollout_timesteps = self.backward_simulation(
            condition, uncondition, clean.size(), simulation_steps,
            with_grad=with_generator_graph, initial_noise=noise,
            initial_noise_is_synchronized=True, noise_generator=noise_generator,
            rollout_seed=rollout_seed, randomize_timesteps=True,
        )

        # Latent features can reuse Wan shards only when CP partitions match;
        # spatial pooling still needs the complete grid before tracker sharding.
        token_grids = self._token_grids_for_latents(clean)
        latent_mode = self._uses_latent_representations()
        tracker_cp_group = self._tracker_context_parallel_group()
        net = getattr(self, "net", None)
        wan_cp_group = getattr(net, "_cp_group", None)
        same_cp_partition = False
        if tracker_cp_group is not None and wan_cp_group is not None:
            same_cp_partition = tuple(
                dist.get_process_group_ranks(wan_cp_group)
            ) == tuple(dist.get_process_group_ranks(tracker_cp_group))
        if latent_mode:
            source_token_grids = token_grids
            pool_enabled = (
                getattr(self.config, "latent_feature_spatial_pool", (1, 1)) != (1, 1)
            )
            gather_latent_tokens = not same_cp_partition or pool_enabled
            feature_kwargs = self._paired_feature_kwargs(clean)
            teacher_context = self._project_teacher_context(text)
            # Both distributions use the same noisy latent feature query.
            # Its matching timestep is passed to the frozen Wan teacher.
            # The tracker retains its original rollout-time conditioning.
            real_features = (
                self._represent_latent(
                    clean,
                    text,
                    requires_grad=False,
                    gather_context_parallel=gather_latent_tokens,
                    projected_context=teacher_context, **feature_kwargs,
                )
                if include_real
                else ()
            )
            fake_features = self._represent_latent(
                fake,
                text,
                requires_grad=with_generator_graph,
                gather_context_parallel=gather_latent_tokens,
                projected_context=teacher_context, **feature_kwargs,
            )
            fake_features, pooled_grids = self._pool_latent_tracker_features(
                fake_features, source_token_grids
            )
            if include_real:
                real_features, token_grids = self._pool_latent_tracker_features(
                    real_features, source_token_grids
                )
            else:
                token_grids = pooled_grids
        else:
            real_features = fake_features = None
        if not latent_mode:
            real_features = (
                self._represent_real_context_parallel(
                    clean,
                    token_grids,
                )
                if include_real
                else ()
            )
            fake_features = self._represent(
                fake,
                requires_grad=with_generator_graph,
            )
        # Real tokens enter D detached. Fake tokens retain their G graph through
        # sharding and normalization; the D view is detached at the return below.
        if tracker_cp_group is not None:
            tracker_cp_size = dist.get_world_size(tracker_cp_group)
            tracker_cp_rank = dist.get_rank(tracker_cp_group)
            if latent_mode and include_real and (not same_cp_partition or pool_enabled):
                real_features = tuple(
                    _token_shard(value, tracker_cp_size, tracker_cp_rank)
                    for value in real_features
                )
        normalized_real_tokens = tuple(
            discriminator.normalize(real_tokens).detach()
            for discriminator, real_tokens in zip(
                self.representation_fields, real_features
            )
        )

        graph_fake_tokens = []
        for discriminator, fake_tokens in zip(
            self.representation_fields, fake_features
        ):
            if tracker_cp_group is not None and not (
                latent_mode and same_cp_partition and not pool_enabled
            ):
                fake_tokens = _token_shard(
                    fake_tokens, tracker_cp_size, tracker_cp_rank
                )
            # Normalization is token-local; avoid full-sequence FP32 work on
            # every CP rank when the tracker consumes only its own shard.
            fake_tokens = discriminator.normalize(fake_tokens)
            graph_fake_tokens.append(fake_tokens)
        graph_fake_tokens = tuple(graph_fake_tokens)
        # Condition the tracker on the rollout's first (noise-side) timestep,
        # matching ImageNet GAN's fixed t=1 convention. Wan uses the explicit
        # RCM RF/Wan scale (0..1000); the tracker consumes that same scale.
        # This is intentionally shared by video and latent-DiT representors.
        tracker_time = rollout_timesteps[0].squeeze(1).to(dtype=clean.dtype)
        # Joint tracker attention never reads masked text suffixes as keys, and
        # text-query outputs do not enter the video-only energy. Compact once.
        text, text_mask = trim_trailing_masked_text(text, text_mask)
        generator_state = _GeneratorState(
            graph_fake_tokens=graph_fake_tokens,
            tracker_time=tracker_time,
            text_embeddings=text,
            text_mask=text_mask,
            token_grids=token_grids,
        )
        return (
            normalized_real_tokens,
            tuple(tokens.detach() for tokens in graph_fake_tokens),
            tracker_time.detach(),
            generator_state,
        )

    def _represent_real_context_parallel(
        self,
        clean: torch.Tensor,
        token_grids: tuple[tuple[int, int, int], ...],
    ) -> tuple[torch.Tensor, ...]:
        """Compute frozen real representations once per CP group and scatter tokens."""
        group = self._tracker_context_parallel_group()
        if group is None:
            return self._represent(clean, requires_grad=False)

        cp_size = dist.get_world_size(group)
        if self.config.decoder_pipeline_stages > 1:
            # Decoder pipeline forward is collective. All stage ranks must enter;
            # its output-owner path already computes each frozen representor once
            # and broadcasts the full token sequence to the pipeline group.
            full_reprs = self._represent(clean, requires_grad=False)
            cp_rank = dist.get_rank(group)
            return tuple(
                _token_shard(representation, cp_size, cp_rank)
                for representation in full_reprs
            )

        source_rank = min(dist.get_process_group_ranks(group))
        full_reprs = (
            self._represent(clean, requires_grad=False)
            if dist.get_rank() == source_rank
            else None
        )
        representation_dtypes = getattr(
            self, "_real_context_parallel_representation_dtypes", None
        )
        if representation_dtypes is None:
            dtype_payload = [
                tuple(representation.dtype for representation in full_reprs)
                if full_reprs is not None
                else None
            ]
            dist.broadcast_object_list(
                dtype_payload,
                src=source_rank,
                group=group,
            )
            representation_dtypes = dtype_payload[0]
            self._real_context_parallel_representation_dtypes = representation_dtypes
        local_reprs = []
        for index, (discriminator, token_grid) in enumerate(
            zip(self.representation_fields, token_grids)
        ):
            global_tokens = math.prod(token_grid)
            local_tokens = (global_tokens + cp_size - 1) // cp_size
            representor_dtype = representation_dtypes[index]
            local = torch.empty(
                clean.shape[0],
                local_tokens,
                discriminator.representor.feat_dim,
                device=clean.device,
                dtype=representor_dtype,
            )
            scatter_list = None
            if full_reprs is not None:
                full = full_reprs[index]
                padding = local_tokens * cp_size - global_tokens
                if padding:
                    full = F.pad(full, (0, 0, 0, padding))
                scatter_list = [
                    chunk if chunk.is_contiguous() else chunk.contiguous()
                    for chunk in full.chunk(cp_size, dim=1)
                ]
            dist.scatter(
                local,
                scatter_list=scatter_list,
                src=source_rank,
                group=group,
            )
            local_reprs.append(local)
        return tuple(local_reprs)

    def _compute_discriminator_step(
        self,
        data_batch: dict[str, Any],
        iteration: int,
        *,
        prepared_batch: _DiscriminatorBatchState | None = None,
        collect_metrics: bool = True,
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        _GeneratorState,
    ]:
        """Train trackers on detached tokens using the configured D objective.

        NextGAN fits the potential's input gradient; Logistic uses softplus losses.
        Field weights are applied before averaging the ensemble loss.
        """
        prepared_batch = prepared_batch or _DiscriminatorBatchState(
            *self._prepare_gan_batch(data_batch, iteration)
        )
        real_token_fields = tuple(
            token.detach() for token in prepared_batch.normalized_real_tokens
        )
        fake_token_fields = tuple(
            token.detach() for token in prepared_batch.detached_fake_tokens
        )
        tracker_time = prepared_batch.tracker_time
        generator_state = prepared_batch.generator_state
        text = generator_state.text_embeddings
        text_mask = generator_state.text_mask
        discriminator_loss = fake_token_fields[0].new_zeros(())
        metrics: dict[str, torch.Tensor] = {}
        tracker_cp_group = self._tracker_context_parallel_group()
        tracker_cp_source = (
            0
            if tracker_cp_group is None
            else min(dist.get_process_group_ranks(tracker_cp_group))
        )
        use_nextgan = self.config.loss_mode == "nextgan"
        # Build repeated conditioning tensors once per discriminator step;
        # every representation field uses the same batch and timestep values.
        if not use_nextgan:
            text_pair = torch.cat((text, text), dim=0)
            time_pair = torch.cat((tracker_time, tracker_time), dim=0)
            mask_pair = (
                None
                if text_mask is None
                else torch.cat((text_mask, text_mask), dim=0)
            )
        else:
            text_pair = time_pair = mask_pair = None
        # One interpolation coefficient per sample is sufficient for all
        # representation fields.  Broadcast it once instead of once per field.
        alpha = None
        if use_nextgan:
            alpha = torch.rand(
                real_token_fields[0].shape[0],
                1,
                1,
                device=real_token_fields[0].device,
            )
            if tracker_cp_group is not None:
                dist.broadcast(alpha, src=tracker_cp_source, group=tracker_cp_group)
        field_count = len(self.representation_fields)
        for index, (discriminator, real_tokens, fake_tokens, token_grid) in enumerate(
            zip(
                self.representation_fields,
                real_token_fields,
                fake_token_fields,
                generator_state.token_grids,
            )
        ):
            real_detached = real_tokens
            fake_detached = fake_tokens
            tracker = discriminator.tracker
            tracker_params = tuple(
                parameter
                for parameter in tracker.parameters()
                if parameter.requires_grad
            )
            if use_nextgan:
                interpolated_tokens = (
                    alpha * real_detached + (1.0 - alpha) * fake_detached
                )
                # Refresh SN once per microbatch. Energy trackers can update
                # just the weights/buffers; preserve the full-forward fallback
                # for trackers with other forward-dependent state.
                refresh = getattr(tracker, "refresh_spectral_norm", None)
                with torch.no_grad():
                    if callable(refresh):
                        refresh()
                    else:
                        discriminator.energy(
                            interpolated_tokens,
                            text,
                            tracker_time,
                            text_mask,
                            token_grid_shape=token_grid,
                        )
                discriminator_term = RecomputeNextGANFunction.apply(
                    real_detached - fake_detached,
                    interpolated_tokens,
                    text,
                    tracker_time,
                    text_mask,
                    discriminator,
                    token_grid,
                    *tracker_params,
                ).mean()
                suffix = f"_{index}" if field_count > 1 else ""
                weighted_term = discriminator_term * discriminator.loss_weight
                if collect_metrics:
                    metrics[f"nextgan_loss{suffix}"] = discriminator_term.detach()
                discriminator_loss = discriminator_loss + weighted_term
                continue
            batch_size = real_detached.shape[0]
            energies = discriminator.energy(
                torch.cat((real_detached, fake_detached), dim=0),
                text_pair,
                time_pair,
                mask_pair,
                token_grid_shape=token_grid,
            )
            real_energy, fake_energy = energies[:batch_size], energies[batch_size:]

            suffix = f"_{index}" if field_count > 1 else ""
            real_energy, fake_energy = _context_parallel_mean(
                torch.stack((real_energy, fake_energy), dim=0),
                tracker_cp_group,
            ).unbind(0)
            real_loss = F.softplus(-real_energy).mean()
            fake_loss = F.softplus(fake_energy).mean()
            discriminator_term = real_loss + fake_loss
            if collect_metrics:
                metrics[f"real_loss{suffix}"] = real_loss.detach()
                metrics[f"fake_loss{suffix}"] = fake_loss.detach()

            weighted_term = discriminator_term * discriminator.loss_weight
            discriminator_loss = discriminator_loss + weighted_term

        if self.representation_fields:
            # Match generator aggregation: each critic contributes equally to
            # the ensemble discriminator objective.
            discriminator_loss = discriminator_loss / len(self.representation_fields)
        if collect_metrics:
            metrics["discriminator_loss"] = discriminator_loss.detach()
        return metrics, discriminator_loss, generator_state

    def _compute_generator_step(
        self, state: _GeneratorState
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Backpropagate through fixed trackers into fake tokens and the student.

        Tracker weights and spectral-norm state stay fixed while their input
        gradient remains active. The generator uses the unscaled ensemble GAN loss.
        """
        fake_token_fields = state.graph_fake_tokens
        tracker_time = state.tracker_time
        generator_loss = fake_token_fields[0].new_zeros(())
        tracker_cp_group = self._tracker_context_parallel_group()
        for tracker_index, (discriminator, fake_tokens, token_grid) in enumerate(
            zip(
                self.representation_fields,
                fake_token_fields,
                state.token_grids,
            )
        ):
            with (
                _freeze_parameters(discriminator.tracker),
                _freeze_spectral_norm_updates(discriminator.tracker),
            ):
                if (
                    self.config.loss_mode in {"nextgan", "logistic"}
                    and getattr(discriminator.representor, "input_domain", "video")
                    == "latent"
                ):
                    fake_energy = RecomputeGeneratorEnergyFunction.apply(
                        fake_tokens,
                        state.text_embeddings,
                        tracker_time,
                        state.text_mask,
                        discriminator,
                        token_grid,
                    )
                else:
                    fake_energy = discriminator.energy(
                        fake_tokens,
                        state.text_embeddings,
                        tracker_time,
                        state.text_mask,
                        token_grid_shape=token_grid,
                    )
                if self.config.loss_mode == "logistic":
                    fake_energy = _context_parallel_mean(
                        fake_energy, tracker_cp_group
                    )
                    generator_term = F.softplus(-fake_energy).mean()
                else:
                    generator_term = -fake_energy.mean()
                    if getattr(discriminator.tracker, "energy_reduction", "mean") == "sum":
                        # Preserve the token-mean generator objective while D
                        # fits the gradient of the summed potential.
                        generator_term = generator_term / math.prod(token_grid)
            generator_loss = (
                generator_loss + generator_term * discriminator.loss_weight
            )
        # Aggregate multiple representation critics as an ensemble mean. This
        # keeps the objective scale independent of how many feature layers
        # are tapped (e.g. layers 7, 11, and 15).
        if self.representation_fields:
            generator_loss = generator_loss / len(self.representation_fields)
        return {
            "gan_generator_loss": generator_loss.detach(),
            "generator_loss": generator_loss.detach(),
        }, generator_loss

    def training_step_closures(
        self,
        data_batch: dict[str, Any],
        iteration: int,
        *,
        grad_accum_iter: int = 0,
    ) -> Iterator[OptimizerClosure]:
        """Consume exactly one fresh dataloader microbatch in the D/G cycle.

        K is critic_steps and A is gradient accumulation. The cursor visits
        K * A discriminator microbatches followed by A generator microbatches.
        Each G backward sees the latest completed D update.
        Noise and trajectories are freshly sampled (and CP-synchronized) by
        _prepare_gan_batch, never replayed from an earlier optimizer step.
        """
        accumulation_window = self._trainer_grad_accum_iter
        if not 0 <= grad_accum_iter < self.training_iteration_microbatches():
            raise ValueError("grad_accum_iter is outside the GAN training cycle")
        is_discriminator = grad_accum_iter < self.config.critic_steps * accumulation_window

        def closure() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
            prepared = _DiscriminatorBatchState(
                *self._prepare_gan_batch(
                    data_batch, iteration, include_real=is_discriminator,
                    with_generator_graph=not is_discriminator,
                )
            )
            if is_discriminator:
                return self._compute_discriminator_step(
                    data_batch, iteration, prepared_batch=prepared
                )[:2]
            return self._compute_generator_step(prepared.generator_state)

        yield OptimizerClosure(
            name="discriminator" if is_discriminator else "generator",
            closure=closure,
            optimizer_key="discriminator" if is_discriminator else "net",
            accumulation_steps=accumulation_window,
        )

    @torch.no_grad()
    def validation_step(
        self, data_batch: dict[str, Any], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        clean, condition, uncondition, text, text_mask = (
            self._prepare_conditioned_batch(data_batch)
        )

        initial_noise = self._validation_noise(clean, iteration)
        fake, t_traj = self.backward_simulation(
            condition,
            uncondition,
            clean.size(),
            n_steps=1,
            with_grad=False,
            initial_noise=initial_noise,
            initial_noise_is_synchronized=True,
        )
        latent_mode = self._uses_latent_representations()
        token_grids = self._token_grids_for_latents(clean)
        if latent_mode:
            # Keep validation on the same representation contract as training:
            # real/fake use shared feature noise and its matching timestep
            # through the frozen base-only DiT, without invoking the VAE decoder.
            feature_kwargs = self._paired_feature_kwargs(clean)
            real_reprs = self._represent_latent(
                clean, text, requires_grad=False, **feature_kwargs
            )
            fake_reprs = self._represent_latent(
                fake, text, requires_grad=False, **feature_kwargs
            )
            real_reprs, pooled_grids = self._pool_latent_tracker_features(real_reprs, token_grids)
            fake_reprs, _ = self._pool_latent_tracker_features(fake_reprs, token_grids)
            token_grids = pooled_grids
        else:
            real_reprs = self._represent(clean, requires_grad=False)
            fake_reprs = self._represent(fake, requires_grad=False)
        tracker_time = t_traj[0].squeeze(1).to(dtype=clean.dtype)

        metrics: dict[str, torch.Tensor] = {}
        losses = []
        field_count = len(self.representation_fields)
        for index, (discriminator, real, predicted, token_grid) in enumerate(
            zip(
                self.representation_fields,
                real_reprs,
                fake_reprs,
                token_grids,
            )
        ):
            real_normalized = discriminator.normalize(real)
            fake_normalized = discriminator.normalize(predicted)
            real_energy = discriminator.energy(
                real_normalized,
                text,
                tracker_time,
                text_mask,
                token_grid_shape=token_grid,
            )
            fake_energy = discriminator.energy(
                fake_normalized,
                text,
                tracker_time,
                text_mask,
                token_grid_shape=token_grid,
            )
            representation_mse = F.mse_loss(predicted.float(), real.float())
            suffix = f"_{index}" if field_count > 1 else ""
            metrics[f"validation_representation_mse{suffix}"] = representation_mse
            metrics[f"validation_real_energy{suffix}"] = real_energy.mean()
            metrics[f"validation_fake_energy{suffix}"] = fake_energy.mean()
            metrics[f"validation_energy_gap{suffix}"] = (
                real_energy - fake_energy
            ).mean()
            losses.append(representation_mse)
        return metrics, torch.stack(losses).mean()
