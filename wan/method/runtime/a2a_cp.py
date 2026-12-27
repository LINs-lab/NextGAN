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

# from neophilia; Author: Qsh (qsh.zh27@gmail.com) Kaiwen Zheng (zkwthu@gmail.com)

from typing import Any, Callable, List, Optional, Tuple, Union

import torch
import torch.distributed as dist
from einops import rearrange
from torch.distributed import ProcessGroup

from method.runtime.attention import attention
from method.runtime.kv_cache import AttnContext, KVCacheMode
from method.runtime.rope import apply_rope


def post_all2all(local_seq_2_local_head, seq_world_size):
    def post_func(input):
        # b, s, n, h
        if local_seq_2_local_head:
            output = rearrange(input, "w bs seq h d -> bs (w seq) h d")
        else:
            output = rearrange(input, "w bs s h d -> bs s (w h) d", w=seq_world_size)

        return output

    return post_func


def single_all_to_all(input, local_seq_2_local_head, group):
    seq_world_size = dist.get_world_size(group)

    # b, s, n, h
    if local_seq_2_local_head:
        bs, local_seq_len, num_total_head, head_dim = input.shape
        assert (
            num_total_head % seq_world_size == 0
        ), f"Number of heads ({num_total_head}) must be divisible by the sequence parallel size ({seq_world_size})!"
        input_t = rearrange(input, "bs seq_len (w h) d -> w bs seq_len h d", w=seq_world_size, h=num_total_head // seq_world_size).contiguous()
        post_all2all_fun = post_all2all(local_seq_2_local_head, seq_world_size)
    else:
        bs, global_seq_len, num_local_head, head_dim = input.shape
        input_t = rearrange(input, "bs (w s) h d -> w bs s h d", w=seq_world_size, s=global_seq_len // seq_world_size).contiguous()
        post_all2all_fun = post_all2all(local_seq_2_local_head, seq_world_size)

    output = torch.empty_like(input_t)
    dist.all_to_all_single(output, input_t, group=group)

    res = post_all2all_fun(output)
    return res


def fused_a2a_communicate(
    a2a_inputs: Union[torch.Tensor, List[torch.Tensor]],
    cp_size: int,
    cp_group: ProcessGroup,
    local_seq_2_local_head: bool,
) -> Union[torch.Tensor, List[torch.Tensor]]:
    """Exchange equal-shaped tensors with one deterministic collective."""
    is_single = not isinstance(a2a_inputs, list)
    inputs = [a2a_inputs] if is_single else a2a_inputs
    if not inputs:
        raise ValueError("fused all-to-all requires at least one tensor")
    reference = inputs[0]
    if any(value.shape != reference.shape for value in inputs[1:]):
        raise ValueError("fused all-to-all inputs must have identical shapes")
    packed_inputs = torch.stack(inputs, dim=0)
    if local_seq_2_local_head:
        packed = rearrange(
            packed_inputs,
            "x bs seq_len (w h) d -> w x bs seq_len h d",
            w=cp_size,
        ).contiguous()
    else:
        packed = rearrange(
            packed_inputs,
            "x bs (w s) h d -> w x bs s h d",
            w=cp_size,
        ).contiguous()
    exchanged = torch.empty_like(packed)
    dist.all_to_all_single(exchanged, packed, group=cp_group)
    if local_seq_2_local_head:
        exchanged = rearrange(
            exchanged, "w x bs seq h d -> x bs (w seq) h d"
        )
    else:
        exchanged = rearrange(
            exchanged, "w x bs s h d -> x bs s (w h) d"
        )
    outputs = list(exchanged.unbind(dim=0))
    return outputs[0] if is_single else outputs


def fused_qkv_a2a_communicate(
    qkv_inputs: List[torch.Tensor],
    cp_size: int,
    cp_group: ProcessGroup,
    local_seq_2_local_head: bool,
) -> List[torch.Tensor]:
    """Exchange Q/K/V with one collective instead of three launches."""
    if len(qkv_inputs) != 3:
        raise ValueError(
            f"fused QKV all-to-all requires three tensors, got {len(qkv_inputs)}"
        )
    return fused_a2a_communicate(
        qkv_inputs, cp_size, cp_group, local_seq_2_local_head
    )


class _SeqAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, group: dist.ProcessGroup, input: torch.Tensor, local_seq_2_local_head: bool) -> torch.Tensor:
        ctx.group = group
        res = single_all_to_all(input, local_seq_2_local_head, group)
        ctx.local_seq_2_local_head = local_seq_2_local_head
        return res

    @staticmethod
    def backward(ctx: Any, *grad_output: torch.Tensor) -> Tuple[None, torch.Tensor, None]:
        return (None, _SeqAllToAll.apply(ctx.group, *grad_output, not ctx.local_seq_2_local_head), None)


class _SeqAllToAllQKV(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cp_size: int,
        local_seq_2_local_head: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.group = group
        ctx.cp_size = cp_size
        ctx.local_seq_2_local_head = local_seq_2_local_head
        q, k, v = fused_qkv_a2a_communicate(
            [q, k, v], cp_size, group, local_seq_2_local_head
        )
        return q, k, v

    @staticmethod
    def backward(ctx: Any, *grad_output: torch.Tensor) -> Tuple[None, torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        q_grad, k_grad, v_grad = _SeqAllToAllQKV.apply(
            ctx.group,
            *grad_output,
            ctx.cp_size,
            not ctx.local_seq_2_local_head,
        )
        return (None, q_grad, k_grad, v_grad, None, None)


class DistributedAttention(torch.nn.Module):
    """Wraps a local attention op with optional Ulysses-style CP (A2A) + optional KV cache."""

    def __init__(self, local_attention: Union[torch.nn.Module, Callable]) -> None:
        super().__init__()
        self.local_attn = local_attention
        self.pg = None

    def set_context_parallel_group(self, group):
        self.pg = group

    def _materialize_kv(self, key: torch.Tensor, value: torch.Tensor, attn_ctx: Optional[AttnContext]) -> Tuple[torch.Tensor, torch.Tensor]:
        if attn_ctx is None or attn_ctx.kv_cache is None:
            return key, value

        cache = attn_ctx.kv_cache
        if attn_ctx.mode == KVCacheMode.DISABLED:
            return key, value
        if attn_ctx.mode == KVCacheMode.APPEND:
            if attn_ctx.block_range is not None:
                assert attn_ctx.block_range == len(cache._cum_ends)
            cache.append(key, value)
            return cache.get()
        if attn_ctx.mode == KVCacheMode.READONLY:
            if attn_ctx.fast_infer:
                prefix_end = cache.get_prefix_end(attn_ctx.block_range)
                if prefix_end == 0:
                    return key, value
                return cache.write_transient(key, value, prefix_end)
            k_cached, v_cached = cache.get(attn_ctx.block_range)
            if k_cached is None:
                return key, value
            return torch.cat([k_cached, key], dim=1), torch.cat([v_cached, value], dim=1)
        raise ValueError(f"Unknown KVCacheMode: {attn_ctx.mode}")

    def _collect_attention_stats(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        key_current: torch.Tensor,
        attn_ctx: Optional[AttnContext],
    ):
        if attn_ctx is None or attn_ctx.attn_observer is None:
            return
        cached_len = key.shape[1] - key_current.shape[1]
        if cached_len <= 0:
            return
        attn_ctx.attn_observer.observe(
            layer_idx=attn_ctx.layer_idx,
            q_block_idx=attn_ctx.q_block_idx,
            query=query.detach(),
            key=key.detach(),
            cached_len=cached_len,
        )

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args: Any, attn_ctx: Optional[AttnContext] = None, **kwargs
    ) -> torch.Tensor:
        """
        query/key/value expected layout (before CP):
          [B, S_local, H_total, D]
        If CP enabled, A2A converts Q/K/V to:
          [B, S_global (=cp*S_local), H_local (=H_total/cp), D]
        KV cache is stored in the SAME layout as local_attn sees.
        """

        pg_size = 1 if self.pg is None else dist.get_world_size(self.pg)
        if pg_size > 1:
            # A2A (Q/K/V): local_seq->global_seq, total_heads->local_heads
            query, key, value = _SeqAllToAllQKV.apply(
                self.pg,
                query,
                key,
                value,
                pg_size,
                True,
            )

        key_current = key
        rope = attn_ctx.rope if attn_ctx is not None else None

        if rope is not None and rope.cached_k_rotated and rope.current_key_freqs is not None:
            key = apply_rope(key, rope.current_key_freqs, fused=rope.use_fused)

        if rope is not None and rope.query_freqs is not None:
            query = apply_rope(query, rope.query_freqs, fused=rope.use_fused)

        if getattr(self.local_attn, "manages_kv_cache", False):
            if getattr(self.local_attn, "accepts_attn_ctx", False):
                out = self.local_attn(query, key, value, *args, attn_ctx=attn_ctx, **kwargs)
            else:
                out = self.local_attn(query, key, value, *args, **kwargs)
        else:
            key, value = self._materialize_kv(key, value, attn_ctx)
            if rope is not None and not rope.cached_k_rotated:
                key = apply_rope(key, rope.key_freqs, fused=rope.use_fused)

            self._collect_attention_stats(query, key, key_current, attn_ctx)
            out = self.local_attn(query, key, value, *args, attn_ctx=attn_ctx, **kwargs)

        if pg_size > 1:
            # A2A back: global_seq->local_seq, local_heads->total_heads
            out = _SeqAllToAll.apply(self.pg, out, False)
        return out


class MinimalA2AAttnOp(DistributedAttention):
    def __init__(self, local_attn=attention, *args, **kwargs):
        del args, kwargs
        super().__init__(local_attn)

    def set_context_parallel_group(self, process_group):
        super().set_context_parallel_group(process_group)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args: Any, **kwargs) -> torch.Tensor:
        results = super().forward(query, key, value, *args, **kwargs)
        return rearrange(results, "b ... h l -> b ... (h l)")
