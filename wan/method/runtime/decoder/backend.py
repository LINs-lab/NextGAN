"""Decoder execution backends independent of training-model loss logic."""

from __future__ import annotations

from typing import Callable, Literal, Protocol, runtime_checkable

import torch
import torch.distributed as dist

from method.runtime.pipeline import (
    TemporalStreamItem,
    TemporalStreamingDecoderPipeline,
    TorchDecoderPipeline,
    TorchPipelineConfig,
    plan_temporal_stream_items,
)


def _representor_input(video: torch.Tensor, representor: torch.nn.Module) -> torch.Tensor:
    """Match decoder video dtype to the frozen representor's parameters.

    The decoder runs in BF16, while some frozen backbones are intentionally
    kept in FP32.  Convolution/linear kernels reject mixed input
    and bias dtypes, so align only the representor branch at this boundary.
    The cast remains differentiable for the training-time representor VJP.
    """
    reference = next(representor.parameters(), None)
    if reference is None:
        reference = next(representor.buffers(), None)
    if reference is not None and reference.is_floating_point():
        return video.to(device=reference.device, dtype=reference.dtype)
    return video


@runtime_checkable
class VideoDecoderBackend(Protocol):
    """Decode normalized latents while preserving the requested grad contract."""

    @property
    def supports_higher_order_latent_gradients(self) -> bool: ...

    def decode(self, latents: torch.Tensor, *, requires_grad: bool) -> torch.Tensor: ...


class LocalTokenizerDecoderBackend:
    """Existing single-rank tokenizer decoder behind an explicit backend seam."""

    def __init__(self, tokenizer) -> None:
        if not hasattr(tokenizer, "decode") or not hasattr(
            tokenizer, "decode_differentiable"
        ):
            raise TypeError(
                "local decoder backend requires decode() and decode_differentiable()"
            )
        self.tokenizer = tokenizer

    @property
    def supports_higher_order_latent_gradients(self) -> bool:
        # The local backend delegates directly to normal PyTorch autograd. A
        # tokenizer may still contain an op without double-backward support,
        # but this backend does not intentionally sever the graph.
        return True

    def decode(self, latents: torch.Tensor, *, requires_grad: bool) -> torch.Tensor:
        if requires_grad and torch.is_grad_enabled():
            return self.tokenizer.decode_differentiable(latents)
        return self.tokenizer.decode(latents)


class WanDecoderInputTransform(torch.nn.Module):
    """Wan latent denormalization plus the stage-0 ``conv2`` projection."""

    def __init__(self, conv2: torch.nn.Module, scale) -> None:
        super().__init__()
        if not isinstance(conv2, torch.nn.Module):
            raise TypeError("Wan decoder input transform requires an nn.Module conv2")
        if not isinstance(scale, (tuple, list)) or len(scale) != 2:
            raise ValueError("Wan decoder scale must contain shift and inverse std")
        shift, inverse_std = scale
        if not isinstance(shift, torch.Tensor) or not isinstance(
            inverse_std, torch.Tensor
        ):
            raise TypeError("Wan decoder scale values must be tensors")
        if shift.ndim != 1 or inverse_std.ndim != 1 or shift.shape != inverse_std.shape:
            raise ValueError("Wan decoder scale tensors must be equal-length vectors")
        self.conv2 = conv2
        self.register_buffer("shift", shift.detach().clone(), persistent=False)
        self.register_buffer(
            "inverse_std", inverse_std.detach().clone(), persistent=False
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        parameter = next(self.conv2.parameters(), None)
        if parameter is not None:
            value = value.to(dtype=parameter.dtype, device=parameter.device)
        shape = (1, self.shift.numel(), 1, 1, 1)
        value = value / self.inverse_std.view(shape) + self.shift.view(shape)
        return self.conv2(value)


def build_wan_recompute_pipeline_backend(
    vae: torch.nn.Module,
    latent_example: torch.Tensor,
    *,
    num_stages: int,
    group: dist.ProcessGroup,
    p2p_link_groups: tuple[dist.ProcessGroup, ...] | None = None,
    schedule: Literal["gpipe", "1f1b"] = "gpipe",
    input_transform: Callable[[torch.Tensor], torch.Tensor],
    gradient_reduction: GradientReduction = "mean",
    temporal_chunk_size: int = 0,
    cuts: tuple[int, ...] | None = None,
    completion_group: dist.ProcessGroup | None = None,
) -> "RecomputePipelineDecoderBackend":
    """Build one rank's Wan decoder PP backend from a full VAE.

    Construction is collective and destructive: every rank must enter with an
    equivalent full Wan VAE. The selected decoder stage is retained on the
    current rank; non-owned decoder parameters and encoder modules are released.
    ``latent_example`` is normalized latent input with batch equal to the number
    of pipeline microbatches. ``input_transform`` must implement the complete
    normalized-latent-to-decoder-input contract (Wan denormalization followed
    by ``vae.conv2``); accepting bare ``vae.conv2`` as an implicit default would
    silently decode normalized latents with the wrong numerical semantics.
    Only stage 0 retains the transform at runtime; all ranks still execute it
    during the collective shape probe.
    """

    from method.runtime.decoder.wan import WanDecoderGraph, take_wan_decoder_stage

    stage_id = dist.get_rank(group)
    local_error: str | None = None
    local_metadata: tuple[object, ...] | None = None
    transform = input_transform
    runtime_device = latent_example.device
    stage_specs: list[
        tuple[tuple[int, ...], torch.dtype, tuple[int, ...], torch.dtype]
    ] = []
    stream_items: tuple[TemporalStreamItem, ...] = ()
    stream_stage_specs: list[
        list[tuple[tuple[int, ...], torch.dtype, tuple[int, ...], torch.dtype]]
    ] = []
    partition_cuts: tuple[int, ...] | None = cuts
    try:
        if not isinstance(latent_example, torch.Tensor) or latent_example.ndim != 5:
            raise ValueError(
                "latent_example must be a 5D [B,C,T,H,W] tensor, got "
                f"{getattr(latent_example, 'shape', None)}"
            )
        if latent_example.shape[0] < 1:
            raise ValueError("latent_example must contain at least one microbatch")
        if not isinstance(num_stages, int) or isinstance(num_stages, bool):
            raise ValueError("num_stages must be an integer")
        if dist.get_world_size(group) != num_stages:
            raise ValueError(
                f"pipeline group size {dist.get_world_size(group)} does not match "
                f"num_stages={num_stages}"
            )
        decoder = getattr(vae, "decoder", None)
        if decoder is None or not hasattr(vae, "conv2"):
            raise TypeError("Wan pipeline builder requires vae.decoder and vae.conv2")
        if not callable(input_transform):
            raise TypeError(
                "Wan pipeline builder requires an explicit callable input_transform"
            )
        if (
            isinstance(temporal_chunk_size, bool)
            or not isinstance(temporal_chunk_size, int)
            or temporal_chunk_size < 0
        ):
            raise ValueError("temporal_chunk_size must be a non-negative integer")
        if temporal_chunk_size > 0 and latent_example.shape[2] < 2:
            raise ValueError("temporal streaming requires at least two latent frames")
        with torch.no_grad():
            transformed = transform(latent_example[:1])
            if not isinstance(transformed, torch.Tensor):
                raise TypeError("Wan pipeline input transform must return a tensor")
            transformed_full = None
            if temporal_chunk_size > 0:
                stream_items = plan_temporal_stream_items(
                    latent_example.shape[0],
                    latent_example.shape[2],
                    temporal_chunk_size,
                )
                transformed_full = transform(latent_example)
                if partition_cuts is None:
                    partition_cuts = WanDecoderGraph.streaming_balanced_cuts(
                        decoder,
                        transformed_full,
                        stream_items,
                        num_stages,
                    )
            graph = WanDecoderGraph.partition(
                decoder, num_stages, cuts=partition_cuts
            )
            activation = transformed
            for stage in graph.stages:
                input_shape = tuple(activation.shape)
                input_dtype = activation.dtype
                activation, _ = stage.forward_step(activation, stage.initial_state())
                stage_specs.append(
                    (
                        input_shape,
                        input_dtype,
                        tuple(activation.shape),
                        activation.dtype,
                    )
                )
            transformed_shape = tuple(transformed.shape)
            transformed_dtype = transformed.dtype
            transformed_device_type = transformed.device.type
            if temporal_chunk_size > 0:
                del activation
                stream_stage_specs = [[] for _ in range(num_stages)]
                stream_states = [
                    [stage.initial_state() for _ in range(latent_example.shape[0])]
                    for stage in graph.stages
                ]
                assert transformed_full is not None
                for item in stream_items:
                    item_activation = transformed_full[
                        item.batch_index : item.batch_index + 1,
                        :,
                        item.temporal_start : item.temporal_end,
                    ]
                    for item_stage_index, item_stage in enumerate(graph.stages):
                        item_input_shape = tuple(item_activation.shape)
                        item_input_dtype = item_activation.dtype
                        item_activation, stream_states[item_stage_index][item.batch_index] = (
                            item_stage.forward_step(
                                item_activation,
                                stream_states[item_stage_index][item.batch_index],
                            )
                        )
                        stream_stage_specs[item_stage_index].append(
                            (
                                item_input_shape,
                                item_input_dtype,
                                tuple(item_activation.shape),
                                item_activation.dtype,
                            )
                        )
            if transformed.device != latent_example.device:
                raise ValueError(
                    "Wan pipeline input transform must preserve device: "
                    f"returned {transformed.device}, expected {latent_example.device}"
                )
            local_metadata = (
                tuple(latent_example.shape),
                str(latent_example.dtype),
                transformed_shape,
                str(transformed_dtype),
                transformed_device_type,
                tuple(stage_specs),
                tuple(stream_items),
                tuple(tuple(specs) for specs in stream_stage_specs),
                partition_cuts,
            )
            # Shape probing must not keep the full graph, all-stage causal
            # caches, or decoded outputs alive while the local stage runtime is
            # constructed. They are especially large for 480p temporal streams.
            del graph, transformed, _
            if temporal_chunk_size > 0:
                del transformed_full, stream_states, item_activation
            else:
                del activation
    except Exception as exc:
        local_error = f"{type(exc).__name__}: {exc}"
    errors: list[str | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, local_error, group=group)
    failures = [f"rank {rank}: {error}" for rank, error in enumerate(errors) if error]
    if failures:
        raise ValueError("Wan decoder pipeline build failed: " + "; ".join(failures))
    metadata: list[tuple[object, ...] | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(metadata, local_metadata, group=group)
    if any(record != metadata[0] for record in metadata[1:]):
        raise ValueError(
            "Wan decoder pipeline build metadata differs across ranks: "
            f"{metadata}"
        )
    post_build_error: str | None = None
    stage = None
    runtime = None
    try:
        stage, _ = take_wan_decoder_stage(
            vae,
            stage_id=stage_id,
            num_stages=num_stages,
            cuts=partition_cuts,
            group=group,
        )
        input_shape, input_dtype, output_shape, output_dtype = stage_specs[stage_id]
        if temporal_chunk_size > 0:
            local_stream_specs = stream_stage_specs[stage_id]
            runtime = TemporalStreamingDecoderPipeline(
                stage,
                stage_index=stage_id,
                num_stages=num_stages,
                group=group,
                p2p_link_groups=p2p_link_groups,
                device=runtime_device,
                items=stream_items,
                item_input_specs=tuple(
                    (spec[0], spec[1]) for spec in local_stream_specs
                ),
                item_output_specs=tuple(
                    (spec[2], spec[3]) for spec in local_stream_specs
                ),
                global_input_shape=(latent_example.shape[0], *input_shape[1:]),
                global_input_dtype=stage_specs[0][1],
                global_output_shape=(
                    latent_example.shape[0],
                    *stage_specs[-1][2][1:],
                ),
            )
        else:
            stage_input = torch.empty(
                input_shape, dtype=input_dtype, device=runtime_device
            )
            stage_output = torch.empty(
                output_shape, dtype=output_dtype, device=runtime_device
            )
            runtime = TorchDecoderPipeline.from_stage(
                stage,
                stage_index=stage_id,
                config=TorchPipelineConfig(
                    num_stages=num_stages,
                    num_microbatches=latent_example.shape[0],
                    schedule=schedule,
                ),
                device=runtime_device,
                group=group,
                input_args=(stage_input,),
                output_args=(stage_output,),
            )
    except Exception as exc:
        post_build_error = f"{type(exc).__name__}: {exc}"
    post_errors: list[str | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(post_errors, post_build_error, group=group)
    post_failures = [
        f"rank {rank}: {error}" for rank, error in enumerate(post_errors) if error
    ]
    if post_failures:
        raise ValueError(
            "Wan decoder pipeline runtime construction failed: "
            + "; ".join(post_failures)
        )
    assert runtime is not None
    # Only stage 0 ever owns or executes the latent preprocessing transform.
    # Do not retain a reference to ``vae.conv2`` (or a user module) on the
    # other pipeline ranks: that would keep its parameters alive and defeat
    # the point of decoder PP memory partitioning.  The non-owner backend
    # never calls this callable, but using ``None`` makes that ownership
    # boundary explicit and also avoids validating unused transform params.
    runtime_transform = transform if stage_id == 0 else None
    if isinstance(runtime_transform, torch.nn.Module):
        runtime_transform = runtime_transform.to(runtime_device)
    return RecomputePipelineDecoderBackend(
        runtime,
        input_transform=runtime_transform,
        gradient_reduction=gradient_reduction,
        completion_group=completion_group,
    )


GradientReduction = Literal["sum", "mean"]


class _RecomputePipelineDecode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, latents: torch.Tensor, backend: "RecomputePipelineDecoderBackend"):
        ctx.backend = backend
        ctx.save_for_backward(latents)
        output = backend._forward_pipeline(latents)
        return backend._replicate_output(output).to(latents.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if torch.is_grad_enabled():
            raise RuntimeError(
                "recompute pipeline decoder does not support higher-order "
                "latent gradients (backward with create_graph=True)"
            )
        backend = ctx.backend
        (latents,) = ctx.saved_tensors
        output_gradient = backend._reduce_output_gradient(grad_output)
        latent_gradient = backend._recompute_input_gradient(latents, output_gradient)
        backend._synchronize_after_backward()
        return latent_gradient, None


class _OwnerPipelineRepresentations(torch.autograd.Function):
    """Run frozen representors once on the decoder output owner.

    The much smaller representation tensors are broadcast to the pipeline
    group. Their gradients are reduced to the owner, where the frozen
    representor VJP is evaluated before the existing exact decoder BPTT.
    """

    @staticmethod
    def forward(ctx, latents, backend, representors):
        ctx.backend = backend
        ctx.save_for_backward(latents)

        owner_output = backend._forward_pipeline(latents)
        raw_video = backend._validate_owner_output(owner_output)
        owner_representations = None
        owner_video = None
        error = None
        if backend.group_rank == backend.output_owner_group_rank:
            try:
                assert raw_video is not None
                owner_video = raw_video.to(latents.dtype).detach().requires_grad_(True)
                with torch.enable_grad():
                    video = (owner_video / 2 + 0.5).clamp(0, 1)
                    owner_representations = tuple(
                        representor.extract_tokens(
                            _representor_input(video, representor),
                            requires_grad=True,
                        )
                        for representor in representors
                    )
                if not all(
                    isinstance(value, torch.Tensor)
                    for value in owner_representations
                ):
                    raise TypeError("representors must return tensors")
            except Exception as exc:
                error = (
                    "decoder output-owner representor forward raised "
                    f"{type(exc).__name__}: {exc}"
                )
        backend.runtime._collective_preflight(error)
        ctx.owner_video = owner_video
        ctx.owner_representations = owner_representations
        # Never return the internal graph tensors directly from this custom
        # Function. PyTorch assigns the outer Function as their grad_fn, which
        # would make the owner-side VJP below recursively re-enter this
        # backward when a representor already returns contiguous tensors.
        communication_values = None
        communication_error = None
        if owner_representations is not None:
            try:
                communication_values = tuple(
                    value.detach().clone() for value in owner_representations
                )
            except Exception as exc:
                communication_error = (
                    "decoder output-owner representation staging raised "
                    f"{type(exc).__name__}: {exc}"
                )
        backend.runtime._collective_preflight(communication_error)
        return backend._broadcast_owner_tensors(
            communication_values, count=len(representors)
        )

    @staticmethod
    def backward(ctx, *representation_gradients):
        if torch.is_grad_enabled():
            raise RuntimeError(
                "owner-only pipeline representations do not support higher-order "
                "latent gradients"
            )
        backend = ctx.backend
        (latents,) = ctx.saved_tensors
        owner_gradients = backend._reduce_tensor_gradients(
            representation_gradients,
            backend._owner_tensor_specs,
            (backend.output_owner_group_rank,) * len(representation_gradients),
            label="output-owner representation",
        )
        output_gradient = None
        owner_vjp_error = None
        vjp_stream = None
        vjp_event = None
        if backend.group_rank == backend.output_owner_group_rank:
            try:
                if ctx.owner_video is None or ctx.owner_representations is None:
                    raise RuntimeError("output-owner representor graph is missing")
                device = backend.runtime.device
                vjp_stream = torch.cuda.Stream(device=device)
                vjp_stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(vjp_stream):
                    torch.autograd.backward(ctx.owner_representations, owner_gradients)
                vjp_event = torch.cuda.Event()
                vjp_event.record(vjp_stream)
            except Exception as exc:
                owner_vjp_error = (
                    "output-owner representor backward raised "
                    f"{type(exc).__name__}: {exc}"
                )

        def output_gradient_ready() -> torch.Tensor:
            # Keep the side-stream object alive until its completion event has
            # been consumed.  CUDA work is asynchronous with respect to this
            # Python frame, so relying only on the event would make stream
            # lifetime implicit.
            nonlocal output_gradient, owner_vjp_error, vjp_stream
            if backend.group_rank == backend.output_owner_group_rank:
                if vjp_event is None or vjp_stream is None:
                    owner_vjp_error = owner_vjp_error or (
                        "output-owner representor backward did not launch"
                    )
                else:
                    torch.cuda.current_stream(backend.runtime.device).wait_event(vjp_event)
                    output_gradient = (
                        ctx.owner_video.grad if ctx.owner_video is not None else None
                    )
                    if output_gradient is None:
                        owner_vjp_error = "representor backward produced no video gradient"
                    else:
                        output_gradient = output_gradient.to(
                            dtype=backend.final_output_dtype,
                            device=backend.runtime.device,
                        )
                        if not output_gradient.is_contiguous():
                            output_gradient = output_gradient.contiguous()
            backend.runtime._collective_preflight(owner_vjp_error)
            if output_gradient is None:
                output_gradient = torch.empty(
                    backend.global_output_shape,
                    dtype=backend.final_output_dtype,
                    device=backend.runtime.device,
                )
            return output_gradient

        # Non-temporal runtimes retain the original synchronous behavior.
        if not isinstance(backend.runtime, TemporalStreamingDecoderPipeline):
            output_gradient = output_gradient_ready()
        latent_gradient = backend._recompute_input_gradient(
            latents,
            output_gradient,
            output_gradient_ready=(
                output_gradient_ready
                if isinstance(backend.runtime, TemporalStreamingDecoderPipeline)
                else None
            ),
        )
        backend._synchronize_after_backward()
        return latent_gradient, None, None


class _DistributedPipelineRepresentations(torch.autograd.Function):
    """Run independent frozen representors concurrently on pipeline ranks."""

    @staticmethod
    def forward(ctx, latents, backend, representors):
        ctx.backend = backend
        ctx.save_for_backward(latents)

        owner_output = backend._forward_pipeline(latents)
        raw_video = backend._validate_owner_output(owner_output)
        owner_video = owner_normalized_video = None
        communication_video = torch.empty(
            backend.global_output_shape,
            dtype=latents.dtype,
            device=backend.runtime.device,
        )
        error = None
        if backend.group_rank == backend.output_owner_group_rank:
            try:
                assert raw_video is not None
                owner_video = raw_video.to(latents.dtype).detach().requires_grad_(True)
                with torch.enable_grad():
                    owner_normalized_video = (owner_video / 2 + 0.5).clamp(0, 1)
                communication_video.copy_(owner_normalized_video.detach())
            except Exception as exc:
                error = (
                    "decoder output-owner video staging raised "
                    f"{type(exc).__name__}: {exc}"
                )
        backend.runtime._collective_preflight(error)
        dist.broadcast(
            communication_video,
            src=backend.output_owner_global_rank,
            group=backend.group,
        )

        worker_video = communication_video.detach().requires_grad_(True)
        local_outputs = [None] * len(representors)
        error = None
        try:
            backend._extract_worker_representations(
                worker_video, representors, local_outputs, requires_grad=True
            )
        except Exception as exc:
            error = (
                "decoder representor worker forward raised "
                f"{type(exc).__name__}: {exc}"
            )
        backend.runtime._collective_preflight(error)

        ctx.owner_video = owner_video
        ctx.owner_normalized_video = owner_normalized_video
        ctx.worker_video = worker_video
        ctx.local_outputs = tuple(local_outputs)
        communication_values = tuple(
            value.detach().clone() if value is not None else None
            for value in local_outputs
        )
        return backend._broadcast_worker_tensors(communication_values)

    @staticmethod
    def backward(ctx, *representation_gradients):
        if torch.is_grad_enabled():
            raise RuntimeError(
                "distributed pipeline representations do not support higher-order "
                "latent gradients"
            )
        backend = ctx.backend
        local_gradients = backend._reduce_tensor_gradients(
            representation_gradients,
            backend._worker_tensor_specs,
            tuple(
                backend._representation_worker_group_rank(index)
                for index in range(len(representation_gradients))
            ),
            label="representor worker",
        )
        local_outputs = []
        output_gradients = []
        for output, gradient in zip(
            ctx.local_outputs, local_gradients, strict=True
        ):
            if output is not None:
                if gradient is None:
                    raise RuntimeError("representor worker gradient is missing")
                local_outputs.append(output)
                output_gradients.append(gradient)

        worker_error = None
        try:
            if local_outputs:
                torch.autograd.backward(tuple(local_outputs), tuple(output_gradients))
            video_gradient = (
                ctx.worker_video.grad
                if ctx.worker_video.grad is not None
                else torch.zeros_like(ctx.worker_video)
            )
            if not video_gradient.is_contiguous():
                video_gradient = video_gradient.contiguous()
        except Exception as exc:
            worker_error = (
                "decoder representor worker backward raised "
                f"{type(exc).__name__}: {exc}"
            )
            video_gradient = torch.zeros_like(ctx.worker_video)
        backend.runtime._collective_preflight(worker_error)
        dist.reduce(
            video_gradient,
            dst=backend.output_owner_global_rank,
            op=dist.ReduceOp.SUM,
            group=backend.group,
        )

        output_gradient = None
        owner_error = None
        if backend.group_rank == backend.output_owner_group_rank:
            try:
                if ctx.owner_video is None or ctx.owner_normalized_video is None:
                    raise RuntimeError("output-owner video graph is missing")
                torch.autograd.backward(ctx.owner_normalized_video, video_gradient)
                output_gradient = ctx.owner_video.grad
                if output_gradient is None:
                    raise RuntimeError("representor backward produced no video gradient")
                output_gradient = output_gradient.to(
                    dtype=backend.final_output_dtype,
                    device=backend.runtime.device,
                )
                if not output_gradient.is_contiguous():
                    output_gradient = output_gradient.contiguous()
            except Exception as exc:
                owner_error = (
                    "decoder output-owner normalization backward raised "
                    f"{type(exc).__name__}: {exc}"
                )
        backend.runtime._collective_preflight(owner_error)
        if output_gradient is None:
            output_gradient = torch.empty(
                backend.global_output_shape,
                dtype=backend.final_output_dtype,
                device=backend.runtime.device,
            )
        (latents,) = ctx.saved_tensors
        latent_gradient = backend._recompute_input_gradient(latents, output_gradient)
        backend._synchronize_after_backward()
        return latent_gradient, None, None


class RecomputePipelineDecoderBackend(torch.nn.Module):
    """Autograd-compatible decoder PP via activation recomputation.

    Forward runs a native pipeline schedule and replicates the last-stage output
    to the pipeline rank pool. Backward reduces the per-rank output gradients,
    reruns the decoder with a linear surrogate loss, and broadcasts the resulting
    stage-0 latent gradient. Every rank in ``runtime.group`` must call ``decode``
    and participate in backward in the same order.

    Decoder parameters and ``input_transform`` must be frozen. This backend is
    intended for a frozen VAE whose cache memory dominates; recomputation trades
    decoder FLOPs for keeping only stage-local cache and parameters on each GPU.

    The recomputation backward is intentionally GPipe even when the runtime's
    normal schedule is 1F1B: PyTorch's interleaved 1F1B P2P state machine is not
    reentrant inside a custom autograd backward and can deadlock.
    """

    def __init__(
        self,
        runtime: TorchDecoderPipeline | TemporalStreamingDecoderPipeline,
        *,
        input_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gradient_reduction: GradientReduction = "mean",
        completion_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if gradient_reduction not in {"sum", "mean"}:
            raise ValueError(
                f"unsupported output gradient reduction {gradient_reduction!r}"
            )
        if any(parameter.requires_grad for parameter in runtime.module.parameters()):
            raise ValueError("recompute pipeline decoder parameters must be frozen")
        transform_parameters = getattr(input_transform, "parameters", None)
        if transform_parameters is not None and any(
            parameter.requires_grad for parameter in transform_parameters()
        ):
            raise ValueError("recompute pipeline input_transform parameters must be frozen")
        self.runtime = runtime
        # Register the stage with normal nn.Module lifecycle traversal. The
        # runtime also references this object for PipelineStage execution, but
        # only this registered edge owns state_dict/device/train semantics.
        self.stage_module = runtime.module
        if isinstance(input_transform, torch.nn.Module):
            self.add_module("input_transform_module", input_transform)
            object.__setattr__(self, "input_transform", input_transform)
        else:
            object.__setattr__(self, "input_transform", input_transform or (lambda value: value))
        self.gradient_reduction = gradient_reduction
        self.completion_group = completion_group
        self.group = runtime.group
        self.group_size = dist.get_world_size(self.group)
        self.group_rank = dist.get_rank(self.group)
        self.input_owner_group_rank = 0
        self._representation_worker_ranks = tuple(
            rank for rank in range(self.group_size) if rank != self.input_owner_group_rank
        ) or (self.input_owner_group_rank,)
        num_stages = runtime.num_stages
        self.output_owner_group_rank = num_stages - 1
        self.input_owner_global_rank = dist.get_global_rank(
            self.group, self.input_owner_group_rank
        )
        self.output_owner_global_rank = dist.get_global_rank(
            self.group, self.output_owner_group_rank
        )
        stage_metadata = (runtime.output_shape, runtime.output_dtype)
        gathered_metadata: list[tuple[tuple[int, ...], torch.dtype] | None] = [
            None
        ] * self.group_size
        dist.all_gather_object(gathered_metadata, stage_metadata, group=self.group)
        final_metadata = gathered_metadata[self.output_owner_group_rank]
        if final_metadata is None:
            raise RuntimeError("last pipeline stage output metadata is missing")
        final_output_shape, self.final_output_dtype = final_metadata
        global_output_shape = getattr(runtime, "global_output_shape", None)
        if global_output_shape is None:
            global_output_shape = (
                runtime.config.num_microbatches,
                *final_output_shape[1:],
            )
        self.global_output_shape = global_output_shape
        self._owner_tensor_specs: tuple[
            tuple[tuple[int, ...], torch.dtype], ...
        ] | None = None
        self._worker_tensor_specs: tuple[
            tuple[tuple[int, ...], torch.dtype], ...
        ] | None = None

    def decode(self, latents: torch.Tensor, *, requires_grad: bool) -> torch.Tensor:
        if requires_grad and torch.is_grad_enabled():
            if not latents.requires_grad:
                raise ValueError(
                    "differentiable pipeline decode requires latents.requires_grad=True"
                )
            return _RecomputePipelineDecode.apply(latents, self)
        with torch.no_grad():
            output = self._forward_pipeline(latents)
        return self._replicate_output(output).to(latents.dtype)

    def represent(
        self,
        latents: torch.Tensor,
        representors: tuple[torch.nn.Module, ...],
        *,
        requires_grad: bool,
    ) -> tuple[torch.Tensor, ...]:
        """Decode once and evaluate representors on the configured workers."""

        if not representors:
            raise ValueError("representation requires at least one representor")
        if requires_grad and torch.is_grad_enabled():
            if not latents.requires_grad:
                raise ValueError(
                    "differentiable representation requires "
                    "latents.requires_grad=True"
                )
            function = (
                _DistributedPipelineRepresentations
                if len(representors) > 1 and self.group_size > 1
                else _OwnerPipelineRepresentations
            )
            result = function.apply(latents, self, representors)
            return result if isinstance(result, tuple) else (result,)

        with torch.no_grad():
            owner_output = self._forward_pipeline(latents)
            raw_video = self._validate_owner_output(owner_output)
            owner_representations = None
            error = None
            if len(representors) > 1 and self.group_size > 1:
                try:
                    video = torch.empty(
                        self.global_output_shape,
                        dtype=latents.dtype,
                        device=self.runtime.device,
                    )
                    if self.group_rank == self.output_owner_group_rank:
                        assert raw_video is not None
                        video.copy_(
                            (raw_video.to(latents.dtype) / 2 + 0.5).clamp(0, 1)
                        )
                    dist.broadcast(
                        video,
                        src=self.output_owner_global_rank,
                        group=self.group,
                    )
                    local_values: list[torch.Tensor | None] = [None] * len(
                        representors
                    )
                    self._extract_worker_representations(
                        video,
                        representors,
                        local_values,
                        requires_grad=False,
                    )
                    owner_representations = tuple(local_values)
                except Exception as exc:
                    error = (
                        "decoder representor worker inference raised "
                        f"{type(exc).__name__}: {exc}"
                    )
                self.runtime._collective_preflight(error)
                return self._broadcast_worker_tensors(owner_representations)
            if self.group_rank == self.output_owner_group_rank:
                try:
                    assert raw_video is not None
                    video = (raw_video.to(latents.dtype) / 2 + 0.5).clamp(0, 1)
                    owner_representations = tuple(
                        representor.extract_tokens(
                            _representor_input(video, representor),
                            requires_grad=False,
                        )
                        for representor in representors
                    )
                except Exception as exc:
                    error = (
                        "decoder output-owner representor inference raised "
                        f"{type(exc).__name__}: {exc}"
                    )
            self.runtime._collective_preflight(error)
            return self._broadcast_owner_tensors(
                owner_representations, count=len(representors)
            )

    def _extract_worker_representations(
        self,
        video: torch.Tensor,
        representors: tuple[torch.nn.Module, ...],
        outputs: list[torch.Tensor | None],
        *,
        requires_grad: bool,
    ) -> None:
        context = torch.enable_grad() if requires_grad else torch.no_grad()
        with context:
            for index, representor in enumerate(representors):
                if self._representation_worker_group_rank(index) != self.group_rank:
                    continue
                outputs[index] = representor.extract_tokens(
                    _representor_input(video, representor),
                    requires_grad=requires_grad,
                )

    def _representation_worker_group_rank(self, index: int) -> int:
        """Assign representors to non-stage-0 ranks when possible."""
        workers = self._representation_worker_ranks
        return workers[index % len(workers)]

    def _broadcast_worker_tensors(
        self,
        local_values: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor, ...]:
        count = len(local_values)
        if self._worker_tensor_specs is None:
            specs: list[tuple[tuple[int, ...], torch.dtype]] = []
            for index, local_value in enumerate(local_values):
                source_group_rank = self._representation_worker_group_rank(index)
                source_global_rank = dist.get_global_rank(self.group, source_group_rank)
                payload = [
                    (tuple(local_value.shape), local_value.dtype)
                    if self.group_rank == source_group_rank and local_value is not None
                    else None
                ]
                dist.broadcast_object_list(
                    payload, src=source_global_rank, group=self.group
                )
                if not isinstance(payload[0], tuple) or len(payload[0]) != 2:
                    raise RuntimeError("invalid representor worker metadata")
                specs.append(payload[0])
            self._worker_tensor_specs = tuple(specs)
        elif len(self._worker_tensor_specs) != count:
            raise RuntimeError("representor worker count changed")

        values = []
        local_error = None
        try:
            for index, (shape, dtype) in enumerate(self._worker_tensor_specs):
                source_group_rank = self._representation_worker_group_rank(index)
                value = local_values[index]
                if self.group_rank != source_group_rank:
                    value = torch.empty(
                        shape, dtype=dtype, device=self.runtime.device
                    )
                elif value is None:
                    raise RuntimeError(f"representor worker {index} returned no tensor")
                elif (tuple(value.shape), value.dtype) != (shape, dtype):
                    raise RuntimeError(
                        f"representor worker {index} metadata changed"
                    )
                if not value.is_contiguous():
                    value = value.contiguous()
                values.append(value)
        except Exception as exc:
            local_error = (
                "representor worker broadcast preparation raised "
                f"{type(exc).__name__}: {exc}"
            )
        self.runtime._collective_preflight(local_error)
        for index, value in enumerate(values):
            source_global_rank = dist.get_global_rank(
                self.group, self._representation_worker_group_rank(index)
            )
            dist.broadcast(value, src=source_global_rank, group=self.group)
        return tuple(values)

    def _reduce_tensor_gradients(
        self,
        gradients: tuple[torch.Tensor | None, ...],
        specs: tuple[tuple[tuple[int, ...], torch.dtype], ...] | None,
        destination_ranks: tuple[int, ...],
        *,
        label: str,
    ) -> tuple[torch.Tensor | None, ...]:
        if specs is None:
            raise RuntimeError(f"{label} metadata is missing")
        if len(gradients) != len(specs) or len(destination_ranks) != len(specs):
            raise RuntimeError(f"{label} gradient count mismatch")
        reduced: list[torch.Tensor | None] = []
        for gradient, (shape, dtype), destination_rank in zip(
            gradients, specs, destination_ranks, strict=True
        ):
            value = (
                torch.zeros(shape, dtype=dtype, device=self.runtime.device)
                if gradient is None
                else gradient.to(dtype=dtype, device=self.runtime.device)
            )
            if not value.is_contiguous():
                value = value.contiguous()
            if self.gradient_reduction == "mean":
                value = value / self.group_size
            dist.reduce(
                value,
                dst=dist.get_global_rank(self.group, destination_rank),
                op=dist.ReduceOp.SUM,
                group=self.group,
            )
            reduced.append(
                value if self.group_rank == destination_rank else None
            )
        return tuple(reduced)

    @property
    def supports_higher_order_latent_gradients(self) -> bool:
        return False

    def _transform_input(
        self,
        latents: torch.Tensor,
        *,
        expected_shape: tuple[int, ...],
        expected_dtype: torch.dtype,
        expected_device: torch.device,
        operation: str,
    ) -> tuple[torch.Tensor | None, str | None]:
        label = f"decoder input_transform {operation}".rstrip()
        try:
            value = self.input_transform(latents)
        except Exception as exc:
            return None, f"{label} raised {type(exc).__name__}: {exc}"
        if not isinstance(value, torch.Tensor):
            return None, f"{label} must return a tensor"
        if tuple(value.shape) != expected_shape:
            return None, (
                f"{label} returned shape {tuple(value.shape)}, "
                f"expected {expected_shape}"
            )
        if value.dtype != expected_dtype:
            return None, (
                f"{label} returned dtype {value.dtype}, expected {expected_dtype}"
            )
        if value.device != expected_device:
            return None, (
                f"{label} returned device {value.device}, expected {expected_device}"
            )
        return value, None

    def _forward_pipeline(self, latents: torch.Tensor) -> torch.Tensor | None:
        if isinstance(self.runtime, TemporalStreamingDecoderPipeline):
            pipeline_input = None
            error = None
            if self.group_rank == self.input_owner_group_rank:
                pipeline_input, error = self._transform_input(
                    latents,
                    expected_shape=self.runtime.global_input_shape,
                    expected_dtype=self.runtime.global_input_dtype,
                    expected_device=self.runtime.device,
                    operation="forward",
                )
            self.runtime._collective_preflight(error)
            return self.runtime.run_forward(pipeline_input)
        schedule = self.runtime.schedule(forward_only=True)
        if self.group_rank == self.input_owner_group_rank:
            expected_shape = (
                self.runtime.config.num_microbatches,
                *self.runtime.input_shape[1:],
            )
            pipeline_input, error = self._transform_input(
                latents,
                expected_shape=expected_shape,
                expected_dtype=self.runtime.input_dtype,
                expected_device=self.runtime.input_device,
                operation="",
            )
            return self.runtime.run(
                schedule,
                pipeline_input,
                preflight_error=error,
            )
        return self.runtime.run(schedule)

    def _replicate_output(self, owner_output: torch.Tensor | None) -> torch.Tensor:
        owner_output = self._validate_owner_output(owner_output)
        if owner_output is None:
            owner_output = torch.empty(
                self.global_output_shape,
                dtype=self.final_output_dtype,
                device=self.runtime.device,
            )
        dist.broadcast(
            owner_output,
            src=self.output_owner_global_rank,
            group=self.group,
        )
        return owner_output

    def _validate_owner_output(
        self, owner_output: torch.Tensor | None
    ) -> torch.Tensor | None:
        error = None
        if self.group_rank == self.output_owner_group_rank:
            if not isinstance(owner_output, torch.Tensor):
                error = "last pipeline stage did not return a tensor"
            elif tuple(owner_output.shape) != self.global_output_shape:
                error = (
                    f"pipeline output has shape {tuple(owner_output.shape)}, "
                    f"expected {self.global_output_shape}"
                )
            elif owner_output.dtype != self.final_output_dtype:
                error = (
                    f"pipeline output dtype is {owner_output.dtype}, "
                    f"expected {self.final_output_dtype}"
                )
        self.runtime._collective_preflight(error)
        return owner_output

    def _broadcast_owner_tensors(
        self,
        owner_values: tuple[torch.Tensor, ...] | None,
        *,
        count: int,
    ) -> tuple[torch.Tensor, ...]:
        if self._owner_tensor_specs is None:
            payload = [None]
            metadata_error = None
            if owner_values is not None:
                try:
                    payload[0] = tuple(
                        (tuple(value.shape), value.dtype) for value in owner_values
                    )
                except Exception as exc:
                    metadata_error = (
                        "output-owner representation metadata preparation raised "
                        f"{type(exc).__name__}: {exc}"
                    )
            self.runtime._collective_preflight(metadata_error)
            dist.broadcast_object_list(
                payload,
                src=self.output_owner_global_rank,
                group=self.group,
            )
            specs = payload[0]
            if not isinstance(specs, tuple) or len(specs) != count:
                raise RuntimeError("invalid output-owner representation metadata")
            self._owner_tensor_specs = specs
        elif len(self._owner_tensor_specs) != count:
            raise RuntimeError("output-owner representation count changed")

        values = None
        local_error = None
        try:
            if owner_values is None:
                values = tuple(
                    torch.empty(shape, dtype=dtype, device=self.runtime.device)
                    for shape, dtype in self._owner_tensor_specs
                )
            else:
                values = tuple(
                    value if value.is_contiguous() else value.contiguous()
                    for value in owner_values
                )
                actual_specs = tuple(
                    (tuple(value.shape), value.dtype) for value in values
                )
                if actual_specs != self._owner_tensor_specs:
                    raise RuntimeError(
                        "output-owner representation metadata changed: "
                        f"{actual_specs} != {self._owner_tensor_specs}"
                    )
        except Exception as exc:
            local_error = (
                "output-owner representation broadcast preparation raised "
                f"{type(exc).__name__}: {exc}"
            )
        self.runtime._collective_preflight(local_error)
        assert values is not None
        for value in values:
            dist.broadcast(
                value,
                src=self.output_owner_global_rank,
                group=self.group,
            )
        return values

    def _synchronize_after_backward(self) -> None:
        """Align FSDP peers after stage-skewed decoder recomputation.

        Pipeline P2P only orders ranks within one decoder pipeline.  Different
        stages can therefore return from backward at different times and enter
        the following FSDP collectives out of order.  The caller supplies the
        minimal FSDP group whose members must advance together.
        """

        if self.completion_group is not None:
            dist.barrier(group=self.completion_group)

    def _reduce_output_gradient(self, grad_output: torch.Tensor) -> torch.Tensor:
        gradient = grad_output.to(
            dtype=self.final_output_dtype,
            device=self.runtime.device,
        )
        if not gradient.is_contiguous():
            gradient = gradient.contiguous()
        if self.gradient_reduction == "mean":
            gradient = gradient / self.group_size
        dist.reduce(
            gradient,
            dst=self.output_owner_global_rank,
            op=dist.ReduceOp.SUM,
            group=self.group,
        )
        return gradient

    def _recompute_input_gradient(
        self,
        latents: torch.Tensor,
        output_gradient: torch.Tensor | None,
        output_gradient_ready: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        latent_recompute = None
        if isinstance(self.runtime, TemporalStreamingDecoderPipeline):
            transformed_input = None
            pipeline_input = None
            with torch.enable_grad():
                error = None
                if self.group_rank == self.input_owner_group_rank:
                    latent_recompute = latents.detach().requires_grad_(True)
                    transformed_input, error = self._transform_input(
                        latent_recompute,
                        expected_shape=self.runtime.global_input_shape,
                        expected_dtype=self.runtime.global_input_dtype,
                        expected_device=self.runtime.device,
                        operation="recompute",
                    )
                    if error is None:
                        assert transformed_input is not None
                        pipeline_input = transformed_input.detach().requires_grad_(True)
                self.runtime._collective_preflight(error)
                transformed_gradient = self.runtime.recompute_input_gradient(
                    pipeline_input,
                    output_gradient,
                    output_gradient_ready=output_gradient_ready,
                )
                owner_backward_error = None
                if self.group_rank == self.input_owner_group_rank:
                    try:
                        if transformed_gradient is None:
                            raise RuntimeError(
                                "temporal pipeline returned no stage-0 gradient"
                            )
                        torch.autograd.backward(transformed_input, transformed_gradient)
                        if latent_recompute.grad is None:
                            raise RuntimeError(
                                "temporal pipeline produced no latent gradient"
                            )
                    except Exception as exc:
                        owner_backward_error = (
                            "decoder input-transform backward raised "
                            f"{type(exc).__name__}: {exc}"
                        )
                self.runtime._collective_preflight(owner_backward_error)
            latent_gradient = (
                latent_recompute.grad
                if self.group_rank == self.input_owner_group_rank
                else torch.empty_like(latents)
            )
            dist.broadcast(
                latent_gradient,
                src=self.input_owner_global_rank,
                group=self.group,
            )
            return latent_gradient
        recompute_runtime = self.runtime.rebuild(schedule="gpipe")
        with torch.enable_grad():
            schedule = recompute_runtime.schedule(
                loss_fn=lambda output, gradient: (output * gradient).sum()
            )
            transform_error = None
            if self.group_rank == self.input_owner_group_rank:
                try:
                    latent_recompute = latents.detach().requires_grad_(True)
                    transformed_input = self.input_transform(latent_recompute)
                    if not isinstance(transformed_input, torch.Tensor):
                        raise TypeError("decoder input_transform must return a tensor")
                except Exception as exc:
                    transform_error = (
                        "decoder input_transform recompute raised "
                        f"{type(exc).__name__}: {exc}"
                    )
            self.runtime._collective_preflight(transform_error)
            if self.group_rank == self.input_owner_group_rank:
                # PipelineStage owns the backward of its input activation. Make
                # that activation a leaf, then propagate its gradient through
                # the transform exactly once after the schedule completes.
                pipeline_input = transformed_input.detach().requires_grad_(True)
                recompute_runtime.run(
                    schedule,
                    pipeline_input,
                    target=output_gradient,
                    losses=[],
                )
                owner_backward_error = None
                try:
                    if pipeline_input.grad is None:
                        raise RuntimeError(
                            "pipeline recomputation did not produce a "
                            "transformed-input gradient"
                        )
                    torch.autograd.backward(transformed_input, pipeline_input.grad)
                except Exception as exc:
                    owner_backward_error = (
                        "decoder input-transform backward raised "
                        f"{type(exc).__name__}: {exc}"
                    )
            else:
                owner_backward_error = None
                recompute_runtime.run(
                    schedule,
                    target=output_gradient,
                    losses=[],
                )
        if (
            owner_backward_error is None
            and self.group_rank == self.input_owner_group_rank
            and latent_recompute.grad is None
        ):
            owner_backward_error = (
                "pipeline recomputation did not produce a latent gradient"
            )
        self.runtime._collective_preflight(owner_backward_error)
        if self.group_rank == self.input_owner_group_rank:
            latent_gradient = latent_recompute.grad
        else:
            latent_gradient = torch.empty_like(latents)
        dist.broadcast(
            latent_gradient,
            src=self.input_owner_global_rank,
            group=self.group,
        )
        return latent_gradient
