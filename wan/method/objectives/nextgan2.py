"""NextGAN2 feature whitening, raw vector objectives and frozen tracker VJP."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from method.objectives.representation_factory import (
    TrackedRepresentation,
    build_representation_modules,
)


def _chunked_coordinate_mean(field, bearing=None, *, chunk_elements=64 * 1024):
    """Reduce large token fields with no field-sized arithmetic temporary."""
    if bearing is not None and field.shape != bearing.shape:
        raise ValueError(
            f"field and bearing shapes differ: {field.shape} != {bearing.shape}"
        )
    if field.numel() == 0:
        return field.mean()

    if field.ndim == 0:
        return (
            field.square() if bearing is None else 2 * field * bearing - field.square()
        )

    # dot dispatches directly to a reduction kernel.  Unlike ``(a * b).sum()``,
    # it does not first allocate an output with one element per coordinate.  The
    # Wan 14B run has only a few MiB of headroom at this point in the forward, so
    # even the previous 4M-coordinate (16 MiB FP32) chunks could not be created.
    if field.is_contiguous() and (bearing is None or bearing.is_contiguous()):
        field_flat = field.view(-1)
        field_energy = torch.dot(field_flat, field_flat)
        if bearing is None:
            return field_energy / field.numel()
        cross = torch.dot(field_flat, bearing.view(-1))
        return (2 * cross - field_energy) / field.numel()

    # Preserve a bounded fallback for non-contiguous inputs.  Keep the two
    # elementwise products separate so peak scratch is one small chunk.
    axis = max(range(field.ndim), key=lambda dim: field.shape[dim])
    chunks = min(
        field.shape[axis],
        max(1, (field.numel() + chunk_elements - 1) // chunk_elements),
    )
    field_chunks = field.chunk(chunks, dim=axis)
    bearing_chunks = (
        (None,) * len(field_chunks)
        if bearing is None
        else bearing.chunk(chunks, dim=axis)
    )
    total = None
    for field_chunk, bearing_chunk in zip(field_chunks, bearing_chunks):
        if bearing_chunk is None:
            partial = field_chunk.square().sum()
        else:
            cross = (field_chunk * bearing_chunk).sum()
            energy = field_chunk.square().sum()
            partial = 2 * cross - energy
        total = partial if total is None else total + partial
    return total / field.numel()


def nextgan2_generator_loss(field, bearing):
    """Signed coordinate mean; differentiate both inputs with bounded scratch memory."""
    if field.dtype in (torch.float16, torch.bfloat16):
        field = field.float()
    if bearing.dtype in (torch.float16, torch.bfloat16):
        bearing = bearing.float()
    return _chunked_coordinate_mean(field, bearing)


class RecomputeGeneratorFieldFunction(torch.autograd.Function):
    """Replay the frozen FP32 tracker only when its query VJP is needed.

    Wan's differentiable final rollout and feature tap consume nearly all of
    an H200.  Keeping the tracker activations from the generator-loss forward
    on top of that graph can OOM even though the tracker is frozen.  Return the
    exact field in forward, retain only its small inputs, then rebuild the
    tracker under activation checkpointing during backward.
    """

    @staticmethod
    def forward(ctx, text, query, timestep, text_mask, tracker, token_grid_shape):
        with torch.autocast(
            device_type=query.device.type, enabled=False, cache_enabled=False
        ):
            field = tracker(
                text.detach().float(),
                query.float(),
                timestep.float(),
                text_mask,
                token_grid_shape=token_grid_shape,
            )
        ctx.save_for_backward(text.detach(), query.detach(), timestep.detach())
        ctx.text_mask = text_mask
        ctx.tracker = tracker
        ctx.token_grid_shape = token_grid_shape
        return field

    @staticmethod
    def backward(ctx, field_gradient):
        text, saved_query, timestep = ctx.saved_tensors
        with (
            torch.enable_grad(),
            fixed_tracker(ctx.tracker) as tracker,
            torch.autocast(
                device_type=saved_query.device.type,
                enabled=False,
                cache_enabled=False,
            ),
        ):
            previous_checkpoint = getattr(
                tracker, "_force_activation_checkpoint", False
            )
            tracker._force_activation_checkpoint = True
            query = saved_query.detach().requires_grad_(True)
            try:
                field = tracker(
                    text.float(),
                    query.float(),
                    timestep.float(),
                    ctx.text_mask,
                    token_grid_shape=ctx.token_grid_shape,
                )
                query_gradient = torch.autograd.grad(
                    field, query, field_gradient, allow_unused=False
                )[0]
            finally:
                tracker._force_activation_checkpoint = previous_checkpoint
        return None, query_gradient, None, None, None, None


class _RecomputeTracker:
    """Checkpoint the tracker call, keeping field wrappers in the ordinary graph.

    Observers can inspect the frozen tracker's state through this view. The
    field wrapper runs once; its operations and actual tracker time are shared
    by the forward value and backward derivative.
    """

    def __init__(self, tracker):
        self.tracker = tracker

    def __getattr__(self, name):
        return getattr(self.tracker, name)

    def __call__(self, text, query, timestep, text_mask=None, *, token_grid_shape):
        return RecomputeGeneratorFieldFunction.apply(
            text,
            query,
            timestep,
            text_mask,
            self.tracker,
            token_grid_shape,
        )


@contextmanager
def fixed_tracker(tracker):
    """Freeze weights and spectral-norm state while preserving query gradients."""
    module = tracker.module if isinstance(tracker, DDP) else tracker
    parameters = [(p, p.requires_grad) for p in module.parameters()]
    training = [(child, child.training) for child in module.modules()]
    try:
        for parameter, _ in parameters:
            parameter.requires_grad_(False)
        module.eval()
        yield module
    finally:
        for parameter, requires_grad in parameters:
            parameter.requires_grad_(requires_grad)
        for child, was_training in training:
            child.training = was_training


class NextGAN2Scattering(TrackedRepresentation):
    """Fixed feature-space vector field with EMA whitening and raw displacement."""

    def __init__(
        self, representor, *, tracker, ema_beta=0.999, tracker_init_seed=42000
    ):
        super().__init__(
            representor,
            tracker=tracker,
            loss_weight=1.0,
        )
        if self.tracker_cfg.get("compute_dtype", "fp32") not in {"fp32", "float32"}:
            raise ValueError("NextGAN2 requires an FP32 tracker")
        if not 0 <= ema_beta < 1:
            raise ValueError("ema_beta must be in [0, 1)")
        self.tracker_cfg["compute_dtype"] = "fp32"
        self.beta = float(ema_beta)
        self.tracker_init_seed = int(tracker_init_seed)
        self.representor.requires_grad_(False).eval()
        channels = int(self.representor.feat_dim)
        self.register_buffer("mu_ema", torch.zeros(channels))
        self.register_buffer("x2_ema", torch.zeros(channels))
        self.register_buffer("_ema_inited", torch.zeros(1, dtype=torch.bool))

    def init_tracker(self, text_dim):
        # Match ImageNet's per-field seeds without changing rollout RNG draws.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.tracker_init_seed)
            super().init_tracker(text_dim)
        self.tracker.to(device=self.mu_ema.device, dtype=torch.float32)

    def _features(self, real, projectile, *, generator_phase):
        real = real.detach().float()
        projectile = (
            projectile.float() if generator_phase else projectile.detach().float()
        )
        if not generator_phase:
            with torch.no_grad():
                moments = torch.stack((real.mean((0, 1)), real.square().mean((0, 1))))
                if dist.is_initialized() and dist.get_world_size() > 1:
                    dist.all_reduce(moments)
                    moments.div_(dist.get_world_size())
                if not self._ema_inited.item():
                    self.mu_ema.copy_(moments[0])
                    self.x2_ema.copy_(moments[1])
                    self._ema_inited.fill_(True)
                else:
                    self.mu_ema.lerp_(moments[0], 1 - self.beta)
                    self.x2_ema.lerp_(moments[1], 1 - self.beta)
        elif not self._ema_inited.item():
            raise RuntimeError(
                "initialize feature statistics in the tracker phase first"
            )

        channels = real.shape[-1]
        mu = self.mu_ema.view(1, 1, channels)
        std = (
            (self.x2_ema - self.mu_ema.square())
            .clamp_min(1e-5)
            .sqrt()
            .view(1, 1, channels)
        )

        def normalize(tokens):
            return F.normalize((tokens - mu) / std, dim=-1) * channels**0.5

        return normalize(real), normalize(projectile)

    @staticmethod
    def _field(text, query, tracker, token_grid_shape, text_mask):
        # Alpha is hidden. ImageNet time=1 corresponds to raw Wan time=1000.
        with torch.autocast(
            device_type=query.device.type, enabled=False, cache_enabled=False
        ):
            return tracker(
                text.detach().float(),
                query.float(),
                query.new_full((query.shape[0],), 1000.0).float(),
                text_mask,
                token_grid_shape=token_grid_shape,
            )

    def compute_tracker_loss(
        self,
        real,
        projectile,
        text,
        *,
        token_grid_shape,
        text_mask=None,
        generator=None,
    ):
        real, projectile = self._features(real, projectile, generator_phase=False)
        bearing = self._bearing(real, projectile).detach()
        alpha = torch.rand(
            projectile.shape[0], 1, 1, device=projectile.device, generator=generator
        )
        query = alpha * real + (1 - alpha) * projectile
        field = self._field(text, query, self.tracker, token_grid_shape, text_mask)
        raw_loss = F.mse_loss(field, bearing)
        # ImageNet's local self-normalized MSE, before distributed gradient mean.
        loss = self.loss_weight * raw_loss / raw_loss.detach().clamp_min(1e-8)
        return loss, {
            "tracker": raw_loss.detach(),
            "tracker_field_rms": field.detach().square().mean().sqrt(),
        }

    def compute_generator_loss(
        self,
        real,
        projectile,
        text,
        *,
        token_grid_shape,
        text_mask=None,
        generator=None,
    ):
        real, projectile = self._features(real, projectile, generator_phase=True)
        bearing = self._bearing(real, projectile)
        alpha = torch.rand(
            projectile.shape[0], 1, 1, device=projectile.device, generator=generator
        )
        query = alpha * real + (1 - alpha) * projectile
        with fixed_tracker(self.tracker) as tracker:
            field = self._field(
                text, query, _RecomputeTracker(tracker), token_grid_shape, text_mask
            )
            raw_loss = nextgan2_generator_loss(field, bearing)
        detached_field = field.detach()
        detached_bearing = bearing.detach()
        field_energy = _chunked_coordinate_mean(detached_field)
        alignment = field_energy + _chunked_coordinate_mean(
            detached_field, detached_bearing
        )
        return self.loss_weight * raw_loss, {
            "generator": raw_loss.detach(),
            "generator_alignment": alignment,
            "generator_field_energy": field_energy,
            "generator_field_rms": field_energy.sqrt(),
        }

    def _bearing(self, real, projectile):
        # Feature whitening/token normalization remains active; displacement
        # and predicted field amplitudes are not normalized.
        return real - projectile

    def compute_loss(self, *args, **kwargs):
        raise RuntimeError("NextGAN2 requires separate tracker and generator phases")


def build_nextgan2_matchers(configs, device):
    if not configs:
        raise ValueError("NextGAN2 requires nonempty matchers")
    return build_representation_modules(
        configs,
        device,
        lambda representor, config: NextGAN2Scattering(
            representor,
            tracker=config["tracker"],
            **config["params"],
        ),
    )
