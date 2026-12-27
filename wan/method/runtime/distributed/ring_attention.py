"""Sequence-sharded streaming attention."""

from __future__ import annotations

import torch
import torch.distributed as dist
import os

from method.runtime.rope import apply_rope


class _ReduceWithGrad(torch.autograd.Function):
    """Reduce whose backward is the corresponding source broadcast.

    A bare ``dist.reduce`` inside another autograd Function is sufficient for
    a first VJP, but it drops the collective from the higher-order graph.  GP
    differentiates that VJP once more, so the reduce must expose its adjoint.
    """

    @staticmethod
    def forward(ctx, tensor, dst, group):
        ctx.dst = int(dst)
        ctx.group = group
        # Collectives are in-place.  Preserve the incoming gradient because it
        # may still be referenced by another branch of the attention backward.
        output = tensor.clone()
        dist.reduce(output, dst=ctx.dst, op=dist.ReduceOp.SUM, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        return _BroadcastWithGrad.apply(
            grad_output, ctx.dst, ctx.group
        ), None, None


class _BroadcastWithGrad(torch.autograd.Function):
    """Differentiable broadcast without dist_nn.broadcast's forward clone."""

    @staticmethod
    def forward(ctx, tensor, src, group):
        ctx.src = int(src)
        ctx.group = group
        rank = dist.get_rank()
        if rank == ctx.src:
            output = tensor
            # Keep collective ordering identical on the source rank.
            dist.broadcast(output, src=ctx.src, group=group)
        else:
            output = torch.empty_like(tensor)
            dist.broadcast(output, src=ctx.src, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        rank = dist.get_rank()
        reduced = _ReduceWithGrad.apply(grad_output, ctx.src, ctx.group)
        # Every rank must retain a graph edge through the reduce so its double
        # backward participates in the adjoint broadcast.  A differentiable
        # zero is therefore required on non-source ranks; returning None would
        # again discard their cross-rank Hessian contribution.
        if rank != ctx.src:
            reduced = reduced * 0.0
        return reduced, None, None


def _broadcast_with_grad(tensor, src, group):
    return _BroadcastWithGrad.apply(tensor, int(src), group)


class _WaitBroadcastWithGrad(torch.autograd.Function):
    """Join an asynchronously launched broadcast to the autograd graph.

    The NCCL work is launched before the previous source block is computed.
    ``forward`` waits only at the point where the received buffer is first
    consumed, while ``backward`` keeps the same reduce/broadcast adjoint as
    :class:`_BroadcastWithGrad`.
    """

    @staticmethod
    def forward(ctx, tensor, output, src, group, work, event):
        del event
        if work is not None:
            work.wait()
        ctx.src = int(src)
        ctx.group = group
        ctx.is_source = dist.get_rank() == ctx.src
        return tensor if ctx.is_source else output

    @staticmethod
    def backward(ctx, grad_output):
        reduced = _ReduceWithGrad.apply(grad_output, ctx.src, ctx.group)
        if not ctx.is_source:
            # Preserve the cross-rank graph edge on non-source ranks while
            # ensuring their local input receives no direct gradient.
            reduced = reduced * 0.0
        return reduced, None, None, None, None, None


def _launch_broadcast_with_grad(tensor, src, group, *, input_event=None):
    """Launch a differentiable broadcast without waiting for completion."""
    del input_event
    src = int(src)
    if dist.get_rank() == src:
        output = tensor
    else:
        output = torch.empty_like(tensor)
    work = dist.broadcast(output, src=src, group=group, async_op=True)
    return output, work, None


def _math_block(query, key, value, key_padding_mask=None):
    scores = torch.matmul(query, key.transpose(-2, -1)) * (query.shape[-1] ** -0.5)
    if key_padding_mask is not None:
        # Keep masked logits finite.  A literal -inf creates NaNs in the
        # second derivative when an entire ring block is masked.
        scores = scores.masked_fill(
            ~key_padding_mask[:, None, None, :], torch.finfo(scores.dtype).min
        )
    maximum = scores.max(dim=-1).values
    weights = torch.exp(scores - maximum.unsqueeze(-1))
    if key_padding_mask is not None:
        weights = weights * key_padding_mask[:, None, None, :]
    denominator = weights.sum(dim=-1)
    numerator = torch.matmul(weights, value)
    return numerator.transpose(1, 2), maximum, denominator


def _merge_math_state(state, block):
    """Merge one exact-attention source block into a streaming state."""
    block_numerator, block_maximum, block_denominator = block
    if state is None:
        return block_numerator, block_maximum, block_denominator
    numerator, maximum, denominator = state
    combined_maximum = torch.maximum(maximum, block_maximum)
    old_scale = torch.exp(maximum - combined_maximum)
    new_scale = torch.exp(block_maximum - combined_maximum)
    numerator = (
        old_scale.transpose(1, 2).unsqueeze(-1) * numerator
        + new_scale.transpose(1, 2).unsqueeze(-1) * block_numerator
    )
    denominator = old_scale * denominator + new_scale * block_denominator
    return numerator, combined_maximum, denominator


def _flash_block(query, key, value):
    result = torch.ops.aten._scaled_dot_product_flash_attention.default(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
        0.0, False, False, scale=None,
    )
    return result[0].transpose(1, 2), result[1]


def _streaming_math_attention_impl(
    query,
    key,
    value,
    group,
    key_padding_mask,
    math_query_chunk_size,
    math_dtype,
):
    """Math ring attention implementation used by the forward/replay paths.

    This helper intentionally contains only ordinary differentiable tensor
    operations.  The custom autograd wrapper below can therefore replay one
    complete attention layer while keeping the first backward graph compact.
    """
    ranks = tuple(dist.get_process_group_ranks(group))
    key_value = torch.cat((key, value), dim=-1).contiguous()
    key_dim = key.shape[-1]
    query_t = query.transpose(1, 2).to(dtype=math_dtype)
    query_chunks = (
        (query_t,)
        if math_query_chunk_size is None or query_t.shape[2] <= math_query_chunk_size
        else tuple(
            query_t[:, :, start : start + math_query_chunk_size]
            for start in range(0, query_t.shape[2], math_query_chunk_size)
        )
    )

    # Broadcast each KV shard once and reuse it for every local query tile.
    # Query-major traversal repeated the identical ring collective for every
    # tile (eight times at the production 4095/512 shape).  Source-major
    # traversal preserves each tile's source accumulation order exactly while
    # removing that redundant communication and its duplicate autograd nodes.
    states = [None] * len(query_chunks)
    # Double-buffer the ring: launch the next source broadcast before doing
    # the current source's attention math.  The wait is attached to the
    # differentiable wrapper and therefore occurs exactly when the block is
    # consumed, while preserving the original collective ordering.
    next_output = None
    next_work = None
    next_event = None
    next_source = None
    key_ready_event = None
    if key_value.is_cuda:
        key_ready_event = torch.cuda.Event()
        key_ready_event.record(torch.cuda.current_stream(key_value.device))
    for source_index, source in enumerate(ranks):
        if next_output is None:
            next_output, next_work, next_event = _launch_broadcast_with_grad(
                key_value, source, group, input_event=key_ready_event
            )
            next_source = source
        else:
            source = next_source
        current_output, current_work, current_event, current_source = (
            next_output,
            next_work,
            next_event,
            source,
        )
        if source_index + 1 < len(ranks):
            next_output, next_work, next_event = _launch_broadcast_with_grad(
                key_value, ranks[source_index + 1], group
            )
            next_source = ranks[source_index + 1]
        else:
            next_output, next_work, next_event, next_source = None, None, None, None
        # Attach the completed communication to the autograd graph only when
        # this source block is consumed.  This is deliberately after the
        # next broadcast has been launched, allowing NCCL and math kernels to
        # overlap on their respective streams.
        block = _WaitBroadcastWithGrad.apply(
            key_value, current_output, current_source, group, current_work,
            current_event,
        )
        block_key, block_value = block.split((key_dim, key_dim), dim=-1)
        block_key = block_key.transpose(1, 2).to(dtype=math_dtype)
        block_value = block_value.transpose(1, 2).to(dtype=math_dtype)
        block_mask = None
        if key_padding_mask is not None:
            start = source_index * key.shape[1]
            block_mask = key_padding_mask[:, start : start + key.shape[1]]
        for index, query_chunk in enumerate(query_chunks):
            states[index] = _merge_math_state(
                states[index],
                _math_block(query_chunk, block_key, block_value, block_mask),
            )

    output_chunks = []
    for state in states:
        if state is None:
            raise RuntimeError("ring attention process group is empty")
        numerator, _, denominator = state
        output_chunks.append(
            numerator
            / denominator.clamp_min(
                torch.finfo(numerator.dtype).tiny
            ).transpose(1, 2).unsqueeze(-1)
        )
    return torch.cat(tuple(output_chunks), dim=1)


class _MathRingAttentionBackward(torch.autograd.Function):
    """First/second VJP replay for exact math ring attention.

    The first backward computes dQ/dK/dV under ``create_graph=False`` and
    stores only those tensors.  If a higher-order consumer (the GP loss)
    asks for another backward, this function rebuilds the layer and computes
    the required VJP then.  Consequently the ordinary attention backward
    does not retain all score/softmax intermediates in the GP graph.
    """

    @staticmethod
    def forward(
        ctx,
        grad_output,
        query,
        key,
        value,
        group,
        key_padding_mask,
        math_query_chunk_size,
        math_dtype_code,
    ):
        math_dtype = torch.bfloat16 if math_dtype_code else torch.float32
        with torch.enable_grad():
            q = query.detach().requires_grad_(True)
            k = key.detach().requires_grad_(True)
            v = value.detach().requires_grad_(True)
            output = _streaming_math_attention_impl(
                q, k, v, group, key_padding_mask, math_query_chunk_size, math_dtype
            ).to(dtype=q.dtype)
            dq, dk, dv = torch.autograd.grad(
                output, (q, k, v), grad_output,
                allow_unused=True,
            )
        ctx.save_for_backward(query, key, value, grad_output)
        ctx.group = group
        ctx.key_padding_mask = key_padding_mask
        ctx.math_query_chunk_size = math_query_chunk_size
        ctx.math_dtype_code = math_dtype_code
        return dq, dk, dv

    @staticmethod
    def backward(ctx, grad_dq, grad_dk, grad_dv):
        query, key, value, grad_output = ctx.saved_tensors
        math_dtype = torch.bfloat16 if ctx.math_dtype_code else torch.float32
        # No second-order consumer means there is nothing to propagate.
        if grad_dq is None and grad_dk is None and grad_dv is None:
            return (None,) * 8
        with torch.enable_grad():
            q = query.detach().requires_grad_(True)
            k = key.detach().requires_grad_(True)
            v = value.detach().requires_grad_(True)
            go = grad_output.detach().requires_grad_(True)
            output = _streaming_math_attention_impl(
                q, k, v, ctx.group, ctx.key_padding_mask,
                ctx.math_query_chunk_size, math_dtype,
            ).to(dtype=q.dtype)
            first = torch.autograd.grad(
                output, (q, k, v), go,
                create_graph=True,
                allow_unused=True,
            )
            scalar = None
            for current, incoming in zip(first, (grad_dq, grad_dk, grad_dv)):
                if current is not None and incoming is not None:
                    term = (current * incoming).sum()
                    scalar = term if scalar is None else scalar + term
            if scalar is None:
                return (None,) * 8
            second = torch.autograd.grad(
                scalar, (go, q, k, v), allow_unused=True
            )
        return (*second, None, None, None, None)


class _MathRingAttention(torch.autograd.Function):
    """Exact math ring attention with a graph-free first backward."""

    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        group,
        key_padding_mask,
        math_query_chunk_size,
        math_dtype_code,
    ):
        math_dtype = torch.bfloat16 if math_dtype_code else torch.float32
        with torch.no_grad():
            output = _streaming_math_attention_impl(
                query, key, value, group, key_padding_mask,
                math_query_chunk_size, math_dtype,
            )
        ctx.save_for_backward(query, key, value)
        ctx.group = group
        ctx.key_padding_mask = key_padding_mask
        ctx.math_query_chunk_size = math_query_chunk_size
        ctx.math_dtype_code = math_dtype_code
        return output.to(dtype=query.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        query, key, value = ctx.saved_tensors
        dq, dk, dv = _MathRingAttentionBackward.apply(
            grad_output, query, key, value, ctx.group,
            ctx.key_padding_mask, ctx.math_query_chunk_size,
            ctx.math_dtype_code,
        )
        return dq, dk, dv, None, None, None, None


def streaming_ring_attention(
    query,
    key,
    value,
    group,
    *,
    math_attention: bool,
    key_padding_mask: torch.Tensor | None = None,
    math_query_chunk_size: int | None = None,
    checkpoint_query_chunks: bool = False,
    double_backward_recompute: bool = False,
    math_dtype: torch.dtype | None = None,
):
    """Attend local queries to all sequence shards via differentiable broadcasts."""
    if query.ndim != 4 or key.shape != value.shape or query.shape[:1] != key.shape[:1]:
        raise ValueError("ring attention expects Q/K/V in [B,S,H,D] layout")
    if query.shape[2:] != key.shape[2:]:
        raise ValueError("ring attention requires matching head and head-dim axes")

    ranks = tuple(dist.get_process_group_ranks(group))
    world_size = len(ranks)
    if key_padding_mask is not None:
        expected = key.shape[1] * world_size
        if key_padding_mask.shape != (key.shape[0], expected):
            raise ValueError(
                "Ring key padding mask must have shape "
                f"{(key.shape[0], expected)}, got {tuple(key_padding_mask.shape)}"
            )
        if not math_attention:
            raise ValueError("masked Ring Attention requires math_attention=True")
    key_value = torch.cat((key, value), dim=-1).contiguous()

    output_dtype = query.dtype
    if not math_attention:
        query_flash = query
        output = lse = None
        key_dim = key.shape[-1]
        next_output = next_work = next_event = next_source = None
        key_ready_event = None
        if key_value.is_cuda:
            key_ready_event = torch.cuda.Event()
            key_ready_event.record(torch.cuda.current_stream(key_value.device))
        for source_index, source in enumerate(ranks):
            if next_output is None:
                next_output, next_work, next_event = _launch_broadcast_with_grad(
                    key_value, source, group, input_event=key_ready_event
                )
                next_source = source
            else:
                source = next_source
            current_output, current_work, current_event, current_source = (
                next_output,
                next_work,
                next_event,
                source,
            )
            if source_index + 1 < len(ranks):
                next_output, next_work, next_event = _launch_broadcast_with_grad(
                    key_value, ranks[source_index + 1], group
                )
                next_source = ranks[source_index + 1]
            else:
                next_output, next_work, next_event, next_source = None, None, None, None
            block = _WaitBroadcastWithGrad.apply(
                key_value, current_output, current_source, group, current_work,
                current_event,
            )
            block_key, block_value = block.split((key_dim, key_dim), dim=-1)
            block_output, block_lse = _flash_block(
                query_flash, block_key, block_value
            )
            block_output, block_lse = block_output.float(), block_lse.float()
            if output is None:
                output, lse = block_output, block_lse
                continue
            combined = torch.logaddexp(lse, block_lse)
            weight = (
                torch.exp(block_lse - combined).transpose(1, 2).unsqueeze(-1)
            )
            output = output + weight * (block_output - output)
            lse = combined
        if output is None:
            raise RuntimeError("ring attention process group is empty")
        return output.to(dtype=output_dtype)
    # GP needs a double-backward-capable math kernel.  BF16 math attention is
    # supported by autograd's second derivative and cuts score/weight storage
    # roughly in half; keep FP32 as the default for legacy paths.
    if math_dtype is None:
        math_dtype = (
            torch.bfloat16
            if os.getenv("RCM_RING_MATH_BF16") == "1"
            else torch.float32
        )
    if math_dtype not in {torch.float32, torch.bfloat16}:
        raise ValueError("ring math attention dtype must be float32 or bfloat16")
    if math_query_chunk_size is not None and math_query_chunk_size < 1:
        raise ValueError("math_query_chunk_size must be positive")
    if (
        checkpoint_query_chunks
        and double_backward_recompute
        and torch.is_grad_enabled()
        and any(tensor.requires_grad for tensor in (query, key, value))
    ):
        return _MathRingAttention.apply(
            query,
            key,
            value,
            group,
            key_padding_mask,
            math_query_chunk_size,
            int(math_dtype == torch.bfloat16),
        )
    output = _streaming_math_attention_impl(
        query,
        key,
        value,
        group,
        key_padding_mask,
        math_query_chunk_size,
        math_dtype,
    )
    return output.to(dtype=output_dtype)


def local_rope_frequencies(frequencies, local_sequence, group):
    if frequencies is None or frequencies.shape[0] == local_sequence:
        return frequencies
    world_size = dist.get_world_size(group)
    if frequencies.shape[0] != local_sequence * world_size:
        raise ValueError("RoPE sequence does not match local sequence and CP size")
    rank = dist.get_rank(group)
    return frequencies.narrow(0, rank * local_sequence, local_sequence)


class RingAttentionOp(torch.nn.Module):
    """Wan-compatible context-parallel attention operator."""

    def __init__(self):
        super().__init__()
        self.group = None

    def set_context_parallel_group(self, process_group, ranks=None, stream=None):
        del ranks, stream
        self.group = process_group

    def forward(self, query, key, value, *args, attn_ctx=None, attn_meta=None, **kwargs):
        del args, kwargs
        if self.group is None or dist.get_world_size(self.group) <= 1:
            from method.runtime.attention import attention

            rope = None if attn_ctx is None else attn_ctx.rope
            if rope is not None:
                query = apply_rope(query, rope.query_freqs, fused=rope.use_fused)
                key = apply_rope(key, rope.key_freqs, fused=rope.use_fused)
            return attention(query, key, value)
        if attn_meta is not None and getattr(attn_meta, "mode", "none") != "none":
            raise NotImplementedError("RingAttentionOp currently supports full attention only")
        if getattr(attn_ctx, "kv_cache", None) is not None:
            raise NotImplementedError("RingAttentionOp does not support KV-cache inference")
        rope = None if attn_ctx is None else attn_ctx.rope
        if rope is not None:
            query = apply_rope(
                query,
                local_rope_frequencies(rope.query_freqs, query.shape[1], self.group),
                fused=rope.use_fused,
            )
            key = apply_rope(
                key,
                local_rope_frequencies(rope.key_freqs, key.shape[1], self.group),
                fused=rope.use_fused,
            )
        return streaming_ring_attention(query, key, value, self.group, math_attention=False)
