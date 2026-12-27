# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import torch
from torch import Tensor
from torch.distributed import (
    ProcessGroup,
    all_gather,
    broadcast_object_list,
    get_process_group_ranks,
    get_world_size,
)

from third_party.imaginaire.utils import distributed

_STATIC_BROADCAST_METADATA: dict[
    tuple[ProcessGroup, int, str],
    tuple[int, tuple[int, ...], torch.dtype, str],
] = {}


def _normalize_dim(x: Tensor, dim: int, *, operation: str) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise ValueError(f"seq_dim must be an integer, got {dim!r}")
    if x.ndim == 0:
        raise ValueError(
            f"context-parallel {operation} requires a tensor with at least one dimension"
        )
    return dim % x.ndim


def split_inputs_cp(x: Tensor, seq_dim: int, cp_group: ProcessGroup) -> Tensor:
    """Return this context-parallel rank's sequence shard."""
    cp_size = get_world_size(cp_group)
    seq_dim = _normalize_dim(x, seq_dim, operation="split")

    if x.shape[seq_dim] % cp_size:
        raise ValueError(
            f"sequence dimension {x.shape[seq_dim]} cannot be evenly split "
            f"over CP size {cp_size}"
        )
    x = x.reshape(
        *x.shape[:seq_dim],
        cp_size,
        x.shape[seq_dim] // cp_size,
        *x.shape[(seq_dim + 1) :],
    )
    seq_idx = torch.tensor([cp_group.rank()], device=x.device)
    x = x.index_select(seq_dim, seq_idx)
    # Note that the new sequence length is the original sequence length / cp_size
    x = x.reshape(*x.shape[:seq_dim], -1, *x.shape[(seq_dim + 2) :])
    return x


def cat_outputs_cp(x: Tensor, seq_dim: int, cp_group: ProcessGroup) -> Tensor:
    """Gather and concatenate context-parallel sequence shards."""
    seq_dim = _normalize_dim(x, seq_dim, operation="concat")
    world_size = get_world_size(cp_group)
    gathered_tensors = [torch.zeros_like(x) for _ in range(world_size)]
    all_gather(gathered_tensors, x, group=cp_group)
    return torch.cat(gathered_tensors, dim=seq_dim)


def cat_outputs_cp_with_grad(x: Tensor, seq_dim: int, cp_group: ProcessGroup) -> Tensor:
    """Gather sequence shards while retaining the local shard's autograd graph."""
    seq_dim = _normalize_dim(x, seq_dim, operation="concat")
    cp_size = get_world_size(cp_group)
    gathered_tensors = [torch.zeros_like(x) for _ in range(cp_size)]
    all_gather(gathered_tensors, x, group=cp_group)
    rank = cp_group.rank()
    gathered_tensors[rank] = x
    return torch.cat(gathered_tensors, dim=seq_dim)


def robust_broadcast(tensor: torch.Tensor, src: int, pg: ProcessGroup) -> torch.Tensor:
    """Broadcast a tensor after synchronizing its rank, shape, and dtype."""
    group_ranks = get_process_group_ranks(pg)
    if src not in group_ranks:
        raise ValueError(
            f"broadcast source global rank {src} is not in process group {group_ranks}"
        )

    # Broadcast rank first: callers may provide placeholders with a different
    # number of dimensions on non-source ranks. The old implementation tried
    # to broadcast a shape tensor whose length was ``tensor.dim()`` before
    # exchanging that metadata, which made the advertised shape-agnostic
    # helper fail before it could resize the placeholder.
    source_rank = distributed.get_rank() == src
    ndim = torch.tensor(
        [tensor.dim() if source_rank else -1],
        dtype=torch.long,
        device=tensor.device,
    )
    torch.distributed.broadcast(ndim, src, group=pg)
    ndim_value = int(ndim.item())
    if ndim_value < 0:
        raise RuntimeError(f"broadcast received invalid tensor rank {ndim_value}")
    if source_rank:
        shape = torch.tensor(tensor.shape, dtype=torch.long, device=tensor.device)
    else:
        shape = torch.empty(ndim_value, dtype=torch.long, device=tensor.device)
    torch.distributed.broadcast(shape, src, group=pg)
    dtype_payload = [tensor.dtype if source_rank else None]
    broadcast_object_list(dtype_payload, src=src, group=pg)
    source_dtype = dtype_payload[0]
    if not isinstance(source_dtype, torch.dtype):
        raise RuntimeError(f"broadcast received invalid tensor dtype {source_dtype!r}")

    # Resize the tensor on non-src ranks if necessary
    if distributed.get_rank() != src:
        tensor = torch.empty(
            shape.tolist(),
            dtype=source_dtype,
            device=tensor.device,
        )

    # Now broadcast the tensor data
    torch.distributed.broadcast(tensor, src, group=pg)

    return tensor


def broadcast_tensors(
    tensors: tuple[Tensor, ...],
    process_group: ProcessGroup | None = None,
) -> tuple[Tensor, ...]:
    """Broadcast a tensor batch with one shared shape/dtype metadata exchange.

    Each rank supplies the same number of tensors, on its local device.
    Non-source tensors may have different shapes and dtypes.
    """
    if process_group is None or get_world_size(process_group) == 1:
        return tensors
    source = min(get_process_group_ranks(process_group))
    is_source = distributed.get_rank() == source
    metadata = [
        [(tuple(tensor.shape), tensor.dtype) for tensor in tensors]
        if is_source else None
    ]
    broadcast_object_list(metadata, src=source, group=process_group)
    outputs = []
    for tensor, (shape, dtype) in zip(tensors, metadata[0]):
        tensor = (
            tensor.contiguous() if is_source
            else torch.empty(shape, dtype=dtype, device=tensor.device)
        )
        torch.distributed.broadcast(tensor, src=source, group=process_group)
        outputs.append(tensor)
    return tuple(outputs)


def broadcast(
    item: torch.Tensor | str | None,
    process_group: ProcessGroup | None = None,
    *,
    assume_same_tensor_metadata: bool = False,
    tensor_contract: str | None = None,
) -> torch.Tensor | str | None:
    """
    Broadcast the item from the minimum rank in the specified group(s).
    """
    if process_group is None:
        return item

    min_rank = min(get_process_group_ranks(process_group))
    if isinstance(item, torch.Tensor):
        if assume_same_tensor_metadata:
            # Hot model paths already have a static tensor contract on every CP
            # rank. Avoid three metadata collectives and a Python object
            # collective per activation per simulation step.
            if not isinstance(tensor_contract, str) or not tensor_contract:
                raise ValueError(
                    "static tensor broadcast requires a non-empty tensor_contract"
                )
            cache_key = (process_group, min_rank, tensor_contract)
            metadata = (item.dim(), tuple(item.shape), item.dtype, item.device.type)
            if cache_key not in _STATIC_BROADCAST_METADATA:
                gathered: list[tuple[int, tuple[int, ...], torch.dtype, str] | None] = [
                    None
                ] * get_world_size(process_group)
                torch.distributed.all_gather_object(
                    gathered, metadata, group=process_group
                )
                if any(value != metadata for value in gathered):
                    raise ValueError(
                        "static broadcast metadata differs across ranks: "
                        f"{gathered}"
                    )
                _STATIC_BROADCAST_METADATA[cache_key] = metadata
            torch.distributed.broadcast(item, min_rank, group=process_group)
        else:
            item = robust_broadcast(item, min_rank, process_group)
    elif item is not None:
        broadcastable_list = [item]
        broadcast_object_list(broadcastable_list, min_rank, group=process_group)
        item = broadcastable_list[0]
    return item


def broadcast_split_tensor(
    tensor: torch.Tensor,
    seq_dim: int,
    process_group: ProcessGroup | None = None,
) -> torch.Tensor:
    """
    Broadcast the tensor from the minimum rank in the specified group(s).
    """
    if tensor is None or process_group is None:
        return tensor

    min_rank = min(get_process_group_ranks(process_group))
    tensor = robust_broadcast(tensor, min_rank, process_group)
    return split_inputs_cp(tensor, seq_dim, process_group)
