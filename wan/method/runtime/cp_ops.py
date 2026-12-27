"""Small context-parallel autograd primitives without runtime dependencies."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup


class _ContextParallelMean(torch.autograd.Function):
    """Average replicated CP values while preserving local loss gradients."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, process_group: ProcessGroup) -> torch.Tensor:
        del ctx
        world_size = dist.get_world_size(process_group)
        result = value.detach().clone()
        dist.all_reduce(result, op=dist.ReduceOp.SUM, group=process_group)
        return result / world_size

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        del ctx
        return gradient, None


def context_parallel_mean(
    value: torch.Tensor, process_group: ProcessGroup | None
) -> torch.Tensor:
    """Return the mean of a replicated value across a CP process group."""
    if process_group is None or dist.get_world_size(process_group) <= 1:
        return value
    return _ContextParallelMean.apply(value, process_group)


class _SumContextParallelGradients(torch.autograd.Function):
    """Join gradients of disjoint consumers of a replicated token tensor."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, process_group: ProcessGroup):
        ctx.process_group = process_group
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        result = gradient.contiguous().clone()
        dist.all_reduce(result, op=dist.ReduceOp.SUM, group=ctx.process_group)
        return result, None


def sum_context_parallel_gradients(
    value: torch.Tensor, process_group: ProcessGroup | None
) -> torch.Tensor:
    """Preserve values and sum VJPs before a replicated tensor is repartitioned.

    Local-slot feature gathers retain each rank's own source graph. After
    spatial pooling, tracker shards can consume cells spanning another source
    rank. Sum their contributions before differentiating the pool and gather.
    This is for disjoint downstream shards, not replicated full-sequence losses.
    """
    if not value.requires_grad or process_group is None or dist.get_world_size(process_group) <= 1:
        return value
    return _SumContextParallelGradients.apply(value, process_group)
