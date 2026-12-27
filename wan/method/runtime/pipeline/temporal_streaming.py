"""Stateful temporal pipeline runtime for causal video decoder stages."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class TemporalStreamItem:
    batch_index: int
    temporal_start: int
    temporal_end: int


@dataclass
class _ReplaySnapshot:
    value: torch.Tensor | None
    caches: tuple[torch.Tensor, ...] | None
    initial: bool


def plan_temporal_stream_items(
    batch_size: int,
    temporal_size: int,
    chunk_size: int,
) -> tuple[TemporalStreamItem, ...]:
    """Plan causal chunks with a two-frame cache warm-up.

    Wan's first causal chunk needs two frames to materialize every cache slot.
    Once warm, one-frame chunks are legal and provide the finest pipeline
    granularity without detaching the per-sample causal state.
    """

    if batch_size < 1 or temporal_size < 2 or chunk_size < 1:
        raise ValueError(
            "temporal streaming requires batch_size>=1, temporal_size>=2, "
            "and chunk_size>=1"
        )
    boundaries = [(0, min(max(2, chunk_size), temporal_size))]
    start = boundaries[0][1]
    while start < temporal_size:
        end = min(start + chunk_size, temporal_size)
        boundaries.append((start, end))
        start = end
    return tuple(
        TemporalStreamItem(batch_index, start, end)
        for start, end in boundaries
        for batch_index in range(batch_size)
    )


class TemporalStreamingDecoderPipeline:
    """Pipeline one causal video as stateful temporal chunks.

    Forward keeps causal state local to each stage and overlaps a stage's P2P
    send with computation of its next temporal item. Backward replays each
    complete stage one temporal item at a time and propagates the boundary
    gradient one temporal item at a time in reverse causal order. This lets an
    upstream stage begin backward as soon as the corresponding downstream
    boundary gradient is ready while preserving exact gradients through the
    stage-local causal caches.
    """

    def __init__(
        self,
        stage: torch.nn.Module,
        *,
        stage_index: int,
        num_stages: int,
        group: dist.ProcessGroup,
        p2p_link_groups: tuple[dist.ProcessGroup, ...] | None = None,
        device: torch.device,
        items: tuple[TemporalStreamItem, ...],
        item_input_specs: tuple[tuple[tuple[int, ...], torch.dtype], ...],
        item_output_specs: tuple[tuple[tuple[int, ...], torch.dtype], ...],
        global_input_shape: tuple[int, ...],
        global_input_dtype: torch.dtype,
        global_output_shape: tuple[int, ...],
    ) -> None:
        if dist.get_world_size(group) != num_stages:
            raise ValueError("temporal pipeline group size must equal num_stages")
        if stage_index != dist.get_rank(group):
            raise ValueError("temporal pipeline stage index must match group rank")
        if p2p_link_groups is not None and len(p2p_link_groups) != num_stages - 1:
            raise ValueError("temporal pipeline requires one P2P group per stage link")
        if len(items) < 1:
            raise ValueError("temporal pipeline requires at least one stream item")
        if len(item_input_specs) != len(items) or len(item_output_specs) != len(items):
            raise ValueError("temporal pipeline item metadata length mismatch")
        self.stage = stage.to(device)
        self.module = stage
        self.stage_index = stage_index
        self.num_stages = num_stages
        self.group = group
        self.p2p_link_groups = p2p_link_groups
        self.device = device
        self.items = items
        self.item_input_specs = item_input_specs
        self.item_output_specs = item_output_specs
        self.global_input_shape = global_input_shape
        self.global_input_dtype = global_input_dtype
        self.global_output_shape = global_output_shape
        self.input_shape = item_input_specs[0][0]
        self.input_dtype = item_input_specs[0][1]
        self.input_device = device
        self.output_shape = item_output_specs[0][0]
        self.output_dtype = item_output_specs[0][1]
        self._tag_stride = len(items)
        # One private stream is enough to overlap decoder P2P with stage
        # compute. Using separate send/receive streams adds ordering states but
        # no useful overlap for the validated one-in-flight schedule.
        self._p2p_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )

    @staticmethod
    def _stream_context(stream):
        if stream is None:
            return nullcontext()
        return torch.cuda.stream(stream)

    def _handoff_to_p2p_stream(self) -> None:
        if self._p2p_stream is not None:
            self._p2p_stream.wait_stream(torch.cuda.current_stream(self.device))

    def _synchronize_p2p_stream(self) -> None:
        """Finish private P2P work before the next collective phase."""
        if self._p2p_stream is not None:
            self._p2p_stream.synchronize()

    def _phase_barrier(self) -> None:
        """Align all stages before changing the P2P protocol phase."""
        if dist.is_initialized() and self.num_stages > 1:
            self._synchronize_p2p_stream()
            dist.barrier(group=self.group)

    def _abort_communicators(self) -> None:
        """Abort P2P communicators so peer ranks fail fast after a stage error."""
        groups = [self.group]
        if self.p2p_link_groups is not None:
            groups.extend(self.p2p_link_groups)
        seen: set[int] = set()
        for group in groups:
            if group is None or id(group) in seen:
                continue
            seen.add(id(group))
            abort = getattr(group, "abort", None)
            if callable(abort):
                try:
                    abort()
                except Exception:
                    pass

    def _forward_step(self, value, state):
        try:
            return self.stage.forward_step(value, state)
        except Exception:
            self._abort_communicators()
            raise

    @property
    def group_rank(self) -> int:
        return dist.get_rank(self.group)

    def _forward_recompute_tag(self, stage_index: int, item_index: int) -> int:
        return 100000 + stage_index * self._tag_stride + item_index

    def _backward_tag(self, stage_index: int, item_index: int) -> int:
        return 200000 + stage_index * self._tag_stride + item_index

    def _collective_preflight(self, local_error: str | None) -> None:
        flag = torch.tensor(
            int(local_error is not None), dtype=torch.int32, device=self.device
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.group)
        if flag.item():
            errors: list[str | None] = [None] * self.num_stages
            dist.all_gather_object(errors, local_error, group=self.group)
            raise ValueError(
                "temporal pipeline preflight failed: "
                + "; ".join(error for error in errors if error is not None)
            )

    def _post_recv(
        self, shape: tuple[int, ...], dtype: torch.dtype, src: int, tag: int
    ):
        value = torch.empty(shape, dtype=dtype, device=self.device)
        if self._p2p_stream is not None:
            value.record_stream(self._p2p_stream)
        if self.p2p_link_groups is None:
            group = self.group
            group_src = src
        else:
            link_index = min(src, self.stage_index)
            group = self.p2p_link_groups[link_index]
            # Pair groups are created in increasing stage order, so the lower
            # stage is local rank 0 and the upper stage is local rank 1.
            group_src = 0 if src == link_index else 1
        with self._stream_context(self._p2p_stream):
            work = dist.irecv(value, group_src=group_src, group=group, tag=tag)
        return value, work

    def _finish_recv(self, value: torch.Tensor, work):
        if work is None:
            raise RuntimeError(
                f"temporal pipeline irecv returned no work handle for "
                f"stage {self.stage_index}, group source {self.group_rank}"
            )
        # NCCL can enqueue a dependency on the current CUDA stream without
        # blocking the Python scheduler.  Keep the synchronous fallback for
        # backends that do not expose block_current_stream().
        block_current_stream = getattr(work, "block_current_stream", None)
        if callable(block_current_stream):
            block_current_stream()
        else:
            work.wait()
        return value

    def _isend(self, value: torch.Tensor, dst: int, tag: int):
        self._handoff_to_p2p_stream()
        if self._p2p_stream is not None:
            value.record_stream(self._p2p_stream)
        if self.p2p_link_groups is None:
            group = self.group
            group_dst = dst
        else:
            link_index = min(self.stage_index, dst)
            group = self.p2p_link_groups[link_index]
            # The link group is ordered [lower stage, upper stage].  Send to
            # the opposite endpoint of this stage, not to the stage number.
            group_dst = 1 if self.stage_index == link_index else 0
        with self._stream_context(self._p2p_stream):
            return dist.isend(value, group_dst=group_dst, group=group, tag=tag)

    def _require_send_work(self, work):
        if work is None:
            raise RuntimeError(
                f"temporal pipeline isend returned no work handle for "
                f"stage {self.stage_index}, group rank {self.group_rank}"
            )
        return work

    @staticmethod
    def _finish_send(pending_send: tuple[object, torch.Tensor] | None) -> None:
        """Complete the single in-flight send and release its activation."""
        if pending_send is not None:
            work, _value = pending_send
            work.wait()

    def run_forward(self, pipeline_input: torch.Tensor | None) -> torch.Tensor | None:
        self._phase_barrier()
        if self.stage_index == 0:
            if not isinstance(pipeline_input, torch.Tensor):
                raise TypeError("temporal pipeline stage 0 requires transformed input")
            if tuple(pipeline_input.shape) != self.global_input_shape:
                raise ValueError(
                    f"temporal pipeline input shape {tuple(pipeline_input.shape)} does not "
                    f"match {self.global_input_shape}"
                )
        states = [self.stage.initial_state() for _ in range(self.global_input_shape[0])]
        outputs: list[list[torch.Tensor]] | None = (
            [[] for _ in range(self.global_input_shape[0])]
            if self.stage_index == self.num_stages - 1
            else None
        )
        pending_send: tuple[object, torch.Tensor] | None = None
        pending_recv = None
        if self.stage_index > 0:
            shape, dtype = self.item_input_specs[0]
            pending_recv = self._post_recv(
                shape, dtype, self.stage_index - 1, 0
            )
        for item_index, item in enumerate(self.items):
            if self.stage_index == 0:
                value = pipeline_input[
                    item.batch_index : item.batch_index + 1,
                    :,
                    item.temporal_start : item.temporal_end,
                ]
            else:
                assert pending_recv is not None
                value = self._finish_recv(*pending_recv)
            value, states[item.batch_index] = self._forward_step(
                value, states[item.batch_index]
            )
            if self.stage_index + 1 < self.num_stages:
                self._finish_send(pending_send)
                if not value.is_contiguous():
                    value = value.contiguous()
                pending_send = (
                    self._require_send_work(
                        self._isend(value, self.stage_index + 1, item_index)
                    ),
                    value,
                )
                # Keep the adjacent-link operation order identical on every
                # stage before posting the next upstream receive.
                self._finish_send(pending_send)
                pending_send = None
            else:
                assert outputs is not None
                outputs[item.batch_index].append(value)
            # Receive and send share one private CUDA stream. Queue the
            # current downstream send before preposting the next upstream
            # receive. Otherwise an unavailable next input can block the
            # current output behind it and create cross-link head-of-line
            # waits between adjacent stages.
            next_recv_index = item_index + 1
            if self.stage_index > 0 and next_recv_index < len(self.items):
                shape, dtype = self.item_input_specs[next_recv_index]
                pending_recv = self._post_recv(
                    shape,
                    dtype,
                    self.stage_index - 1,
                    next_recv_index,
                )
            else:
                pending_recv = None
        self._finish_send(pending_send)
        self._synchronize_p2p_stream()
        if outputs is None:
            return None
        return torch.cat(
            [torch.cat(sample_outputs, dim=2) for sample_outputs in outputs], dim=0
        )

    def recompute_input_gradient(
        self,
        transformed_input: torch.Tensor | None,
        output_gradient: torch.Tensor | None,
        output_gradient_ready: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        """Recompute and backpropagate stage boundaries one temporal item at a time.

        A no-grad forward replay captures only each item's boundary input and
        incoming causal-cache snapshot. Reverse-order backward then rebuilds
        one item graph at a time and explicitly passes the cache gradient
        to the preceding chunk. This is exact causal BPTT with O(1) live
        autograd graphs instead of retaining one graph per temporal item.

        ``output_gradient_ready`` is used by the owner-only representor path:
        it waits for an asynchronously launched output-owner VJP after replay
        and before the first reverse-order backward step.
        """

        if self.stage_index == 0 and transformed_input is None:
            raise TypeError("stage 0 recomputation requires transformed input")

        self._phase_barrier()

        states = [self.stage.initial_state() for _ in range(self.global_input_shape[0])]
        snapshots: list[_ReplaySnapshot] = []
        pending_send: tuple[object, torch.Tensor] | None = None
        pending_recv = None
        if self.stage_index > 0:
            shape, dtype = self.item_input_specs[0]
            pending_recv = self._post_recv(
                shape,
                dtype,
                self.stage_index - 1,
                self._forward_recompute_tag(self.stage_index - 1, 0),
            )
        with torch.no_grad():
            for item_index, item in enumerate(self.items):
                if self.stage_index == 0:
                    assert transformed_input is not None
                    value = transformed_input[
                        item.batch_index : item.batch_index + 1,
                        :,
                        item.temporal_start : item.temporal_end,
                    ]
                else:
                    assert pending_recv is not None
                    value = self._finish_recv(*pending_recv)
                state = states[item.batch_index]
                initial = not state.slots or not all(
                    isinstance(cache, torch.Tensor) for cache in state.slots
                )
                cache_snapshot = tuple(
                    cache.detach()
                    for cache in state.slots
                    if isinstance(cache, torch.Tensor)
                )
                if cache_snapshot and len(cache_snapshot) != len(state.slots):
                    raise RuntimeError(
                        "temporal pipeline cache state mixes tensors and placeholders"
                    )
                snapshots.append(
                    _ReplaySnapshot(value.detach(), cache_snapshot, initial)
                )
                output, next_state = self._forward_step(value, state)
                if not all(
                    isinstance(cache, torch.Tensor) for cache in next_state.slots
                ):
                    raise RuntimeError(
                        "the first temporal pipeline chunk must materialize every "
                        "stage-local causal cache"
                )
                states[item.batch_index] = type(state)(
                    tuple(cache.detach() for cache in next_state.slots)
                )
                if self.stage_index + 1 < self.num_stages:
                    self._finish_send(pending_send)
                    pending_value = (
                        output if output.is_contiguous() else output.contiguous()
                    )
                    forward_tag = self._forward_recompute_tag(
                        self.stage_index, item_index
                    )
                    pending_send = (
                        self._require_send_work(
                            self._isend(
                                pending_value,
                                self.stage_index + 1,
                                forward_tag,
                            )
                        ),
                        pending_value,
                    )
                    self._finish_send(pending_send)
                    pending_send = None
                # Match run_forward's link ordering: the current downstream
                # send must enter the shared P2P stream before the next
                # upstream receive, or the latter can block the former.
                next_recv_index = item_index + 1
                if self.stage_index > 0 and next_recv_index < len(self.items):
                    shape, dtype = self.item_input_specs[next_recv_index]
                    forward_tag = self._forward_recompute_tag(
                        self.stage_index - 1, next_recv_index
                    )
                    pending_recv = self._post_recv(
                        shape, dtype, self.stage_index - 1, forward_tag
                    )
                else:
                    pending_recv = None
        self._finish_send(pending_send)
        self._synchronize_p2p_stream()
        self._phase_barrier()

        # The output-owner representor VJP can run on a side stream while this
        # stage performs the no-grad replay above.  Materialize its gradient
        # only after replay, immediately before reverse-order autograd starts.
        if output_gradient_ready is not None:
            output_gradient = output_gradient_ready()
        if output_gradient is None:
            raise TypeError("temporal pipeline recomputation requires output gradient")

        output_gradients: list[torch.Tensor | None] = [None] * len(self.items)
        if self.stage_index + 1 < self.num_stages:
            reverse_indices = tuple(range(len(self.items) - 1, -1, -1))
            first_item_index = reverse_indices[0]
            shape, dtype = self.item_output_specs[first_item_index]
            pending_recv = self._post_recv(
                shape,
                dtype,
                self.stage_index + 1,
                self._backward_tag(self.stage_index, first_item_index),
            )
        else:
            output_offsets = [0] * self.global_output_shape[0]
            for item_index, item in enumerate(self.items):
                temporal_size = self.item_output_specs[item_index][0][2]
                start = output_offsets[item.batch_index]
                end = start + temporal_size
                output_gradients[item_index] = output_gradient[
                    item.batch_index : item.batch_index + 1,
                    :,
                    start:end,
                ]
                output_offsets[item.batch_index] = end

        cache_gradients: list[tuple[torch.Tensor, ...] | None] = (
            [None] * self.global_input_shape[0]
        )
        transformed_gradient = (
            torch.empty_like(transformed_input)
            if self.stage_index == 0 and transformed_input is not None
            else None
        )
        pending_send = None
        reverse_indices = tuple(range(len(self.items) - 1, -1, -1))
        for reverse_position, item_index in enumerate(reverse_indices):
            item = self.items[item_index]
            if self.stage_index + 1 < self.num_stages:
                assert pending_recv is not None
                output_gradients[item_index] = self._finish_recv(*pending_recv)
                pending_recv = None
            gradient = output_gradients[item_index]
            if gradient is None:
                raise RuntimeError(
                    f"temporal pipeline has no output gradient for item {item_index}"
                )
            snapshot = snapshots[item_index]
            if snapshot.value is None or snapshot.caches is None:
                raise RuntimeError(
                    f"temporal pipeline snapshot {item_index} was released early"
                )
            value = snapshot.value.detach().requires_grad_(True)
            differentiable_cache_inputs = tuple(
                cache.detach().requires_grad_(True)
                for cache in snapshot.caches
            )
            state_type = type(states[item.batch_index])

            def stage_chunk(
                chunk: torch.Tensor,
                *cache_values: torch.Tensor,
                _initial=snapshot.initial,
                _state_type=state_type,
            ):
                chunk_state = (
                    self.stage.initial_state()
                    if _initial
                    else _state_type(tuple(cache_values))
                )
                output, next_state = self._forward_step(chunk, chunk_state)
                if not all(
                    isinstance(cache, torch.Tensor) for cache in next_state.slots
                ):
                    raise RuntimeError(
                        "temporal pipeline replay failed to materialize every cache"
                    )
                return (output, *next_state.slots)

            # The no-grad capture above is the first stage evaluation. Building
            # this single-item graph is the second and final evaluation. Using
            # activation checkpointing here would evaluate the stage a third
            # time during backward, reducing memory at the cost of avoidable
            # compute. The graph is released immediately after this item.
            result = stage_chunk(value, *differentiable_cache_inputs)
            output = result[0]
            current_cache_outputs = tuple(result[1:])
            backward_outputs: tuple[torch.Tensor, ...] = (output,)
            backward_gradients: tuple[torch.Tensor, ...] = (gradient,)
            future_cache_gradients = cache_gradients[item.batch_index]
            if future_cache_gradients is not None:
                if len(current_cache_outputs) != len(future_cache_gradients):
                    raise RuntimeError(
                        "temporal pipeline cache gradient metadata mismatch"
                    )
                backward_outputs += current_cache_outputs
                backward_gradients += future_cache_gradients
            try:
                torch.autograd.backward(
                    backward_outputs,
                    backward_gradients,
                )
            except Exception:
                self._abort_communicators()
                raise
            if differentiable_cache_inputs:
                if any(cache.grad is None for cache in differentiable_cache_inputs):
                    raise RuntimeError(
                        "temporal pipeline recomputation produced no cache gradient"
                    )
                cache_gradients[item.batch_index] = tuple(
                    cache.grad for cache in differentiable_cache_inputs
                )
            else:
                cache_gradients[item.batch_index] = None
            if self.stage_index > 0:
                self._finish_send(pending_send)
                if value.grad is None:
                    raise RuntimeError(
                        "temporal pipeline recomputation produced no item input gradient"
                    )
                pending_value = (
                    value.grad
                    if value.grad.is_contiguous()
                    else value.grad.contiguous()
                )
                backward_tag = self._backward_tag(
                    self.stage_index - 1, item_index
                )
                pending_send = (
                    self._require_send_work(
                        self._isend(
                            pending_value,
                            self.stage_index - 1,
                            backward_tag,
                        )
                    ),
                    pending_value,
                )
                self._finish_send(pending_send)
                pending_send = None
            else:
                if value.grad is None or transformed_gradient is None:
                    raise RuntimeError(
                        "temporal pipeline produced no stage-0 item gradient"
                    )
                transformed_gradient[
                    item.batch_index : item.batch_index + 1,
                    :,
                    item.temporal_start : item.temporal_end,
                ].copy_(value.grad)
            # The receive and send operations share one private CUDA stream.
            # Queue the current upstream send before preposting the next
            # downstream receive; otherwise that receive can sit ahead of the
            # send and create a cross-link head-of-line wait between stages.
            next_recv_position = reverse_position + 1
            if (
                self.stage_index + 1 < self.num_stages
                and next_recv_position < len(reverse_indices)
            ):
                next_item_index = reverse_indices[next_recv_position]
                next_shape, next_dtype = self.item_output_specs[next_item_index]
                backward_tag = self._backward_tag(
                    self.stage_index, next_item_index
                )
                pending_recv = self._post_recv(
                    next_shape,
                    next_dtype,
                    self.stage_index + 1,
                    backward_tag,
                )
            snapshot.value = None
            snapshot.caches = None
            output_gradients[item_index] = None

        if self.stage_index > 0:
            self._finish_send(pending_send)
            self._synchronize_p2p_stream()
            return None
        if transformed_gradient is None:
            raise RuntimeError("temporal pipeline produced no transformed-input gradient")
        self._synchronize_p2p_stream()
        return transformed_gradient
