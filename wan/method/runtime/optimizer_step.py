"""Optimizer-step invariants shared by the standard and distillation trainers."""

from __future__ import annotations

import math

import torch
from torch.distributed.tensor import DTensor, Shard


def _local_gradient(gradient: torch.Tensor) -> torch.Tensor:
    return gradient.to_local() if isinstance(gradient, DTensor) else gradient


def _shard_world_size(gradient: DTensor) -> int:
    shard_dims = [
        index
        for index, placement in enumerate(gradient.placements)
        if isinstance(placement, Shard)
    ]
    if len(shard_dims) != 1:
        raise RuntimeError(
            "gradient clipping expects exactly one DTensor shard dimension, "
            f"got placements={gradient.placements}"
        )
    return int(gradient.device_mesh.size(shard_dims[0]))


@torch.no_grad()
def _clip_optimizer_grad_norm_(
    parameters: tuple[torch.Tensor, ...],
    max_norm: float,
    *,
    error_if_nonfinite: bool,
    sanitize_nonfinite: bool = False,
) -> torch.Tensor:
    """Conservatively clip replicated or HSDP-sharded local gradients.

    This deliberately performs no distributed collective. For a DTensor
    sharded over ``N`` ranks, each local shard is bounded by
    ``max_norm / sqrt(N)``; consequently the norm of the concatenated global
    gradient is bounded by its assigned limit. If one optimizer mixes
    replicated and sharded parameters, the norm budget is split equally in
    squared-norm space so their combined norm is still bounded by
    ``max_norm``.
    """
    first_gradient = next(parameter.grad for parameter in parameters)
    device = _local_gradient(first_gradient).device
    replicated_groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    sharded_groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    shard_world_size: int | None = None

    for parameter in parameters:
        gradient = parameter.grad
        local = _local_gradient(gradient)
        if isinstance(gradient, DTensor):
            world_size = _shard_world_size(gradient)
            if shard_world_size is None:
                shard_world_size = world_size
            elif world_size != shard_world_size:
                raise RuntimeError(
                    "one optimizer cannot mix DTensors with different shard sizes"
                )
            groups = sharded_groups
        else:
            groups = replicated_groups
        groups.setdefault((local.device, local.dtype), []).append(local)

    def local_norm(groups) -> torch.Tensor:
        if not groups:
            return torch.zeros((), device=device, dtype=torch.float32)
        # Cast a packed group rather than launching a conversion per parameter.
        norms = [
            torch.stack(torch._foreach_norm(values, 2.0)).float()
            for values in groups.values()
        ]
        packed = norms[0] if len(norms) == 1 else torch.cat(norms)
        return packed.square().sum().sqrt()

    replicated_norm = local_norm(replicated_groups)
    sharded_norm = local_norm(sharded_groups)
    observed_local_norm = torch.sqrt(
        replicated_norm.square() + sharded_norm.square()
    )
    if sanitize_nonfinite and not torch.isfinite(observed_local_norm):
        # A BF16 reduction can produce an isolated NaN gradient even when the
        # scalar loss is finite.  Clear only those entries before clipping so
        # one bad parameter cannot poison the optimizer state.
        for groups in (replicated_groups, sharded_groups):
            for gradients in groups.values():
                for gradient in gradients:
                    torch.nan_to_num(gradient, nan=0.0, posinf=0.0, neginf=0.0, out=gradient)
        replicated_norm = local_norm(replicated_groups)
        sharded_norm = local_norm(sharded_groups)
        observed_local_norm = torch.sqrt(
            replicated_norm.square() + sharded_norm.square()
        )
    if error_if_nonfinite and not torch.isfinite(observed_local_norm):
        raise RuntimeError(
            "optimizer local gradient norm is non-finite before clipping: "
            f"{observed_local_norm.item()}"
        )

    def clip_local_group(
        groups, norm: torch.Tensor, limit: float
    ) -> None:
        if not groups:
            return
        coefficient = torch.clamp(
            torch.as_tensor(limit, device=norm.device, dtype=torch.float32)
            / (norm + 1.0e-6),
            max=1.0,
        )
        for (_, dtype), values in groups.items():
            torch._foreach_mul_(values, coefficient.to(dtype=dtype))

    active_groups = int(bool(replicated_groups)) + int(bool(sharded_groups))
    group_limit = max_norm / math.sqrt(active_groups)
    clip_local_group(replicated_groups, replicated_norm, group_limit)
    if shard_world_size is not None:
        clip_local_group(
            sharded_groups,
            sharded_norm,
            group_limit / math.sqrt(shard_world_size),
        )
    return observed_local_norm.float()


def prepare_optimizer_step(
    trainer_config,
    optimizer: torch.optim.Optimizer,
    grad_scaler: torch.amp.GradScaler,
) -> torch.Tensor | None:
    """Unscale and clip the gradients owned by one optimizer.

    Gradient clipping is an optimizer-step invariant rather than an optional
    callback.  This is especially important for models with multiple
    optimizers: each optimizer must be unscaled and clipped immediately before
    its own update, using only the parameters it owns.
    """
    # Do not let the logging callback consume a norm cached by a previous step.
    optimizer._last_grad_norm = None
    # Older/custom trainer configs without the new field retain their previous
    # behavior. Every normal Config instance has the field and defaults it on.
    if not getattr(trainer_config, "grad_clip_enabled", False):
        return None

    parameters_by_id = {
        id(parameter): parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.grad is not None
    }
    parameters = tuple(parameters_by_id.values())
    if not parameters:
        return None

    grad_scaler.unscale_(optimizer)
    total_norm = _clip_optimizer_grad_norm_(
        parameters,
        max_norm=float(getattr(trainer_config, "grad_clip_norm", 1.0)),
        error_if_nonfinite=bool(
            getattr(trainer_config, "grad_clip_error_if_nonfinite", True)
        )
        and not grad_scaler.is_enabled(),
        sanitize_nonfinite=bool(
            getattr(trainer_config, "grad_clip_sanitize_nonfinite", False)
        ),
    )
    optimizer._last_grad_norm = total_norm.detach()
    return total_norm
