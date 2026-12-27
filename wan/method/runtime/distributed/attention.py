"""Autograd-safe Ulysses sequence/head exchange."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all


def ulysses_all_to_all(
    value: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    local_sequence_to_local_heads: bool,
) -> torch.Tensor:
    """Exchange sequence shards for head shards, or perform the inverse."""

    if value.ndim != 4:
        raise ValueError(f"Ulysses attention requires rank 4, got {value.ndim}")
    world_size = dist.get_world_size(group)
    split_dim = 2 if local_sequence_to_local_heads else 1
    concat_dim = 1 if local_sequence_to_local_heads else 2
    if value.shape[split_dim] % world_size:
        axis = "heads" if split_dim == 2 else "sequence"
        raise ValueError(
            f"local {axis} dimension {value.shape[split_dim]} must be divisible "
            f"by context parallel size {world_size}"
        )
    inputs = [chunk.contiguous() for chunk in value.chunk(world_size, dim=split_dim)]
    outputs = [torch.empty_like(inputs[0]) for _ in range(world_size)]
    return torch.cat(all_to_all(outputs, inputs, group=group), dim=concat_dim)
