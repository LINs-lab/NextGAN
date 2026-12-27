"""Partitionable, explicitly stateful execution of the Wan causal decoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from method.backbones.vae import (
    CACHE_T,
    AttentionBlock,
    CausalConv3d,
    Decoder3d,
    FeatureCache,
    Resample,
    ResidualBlock,
)


CacheValue = torch.Tensor | str | None


def _balanced_partition_cuts(
    weights: list[int], num_stages: int
) -> tuple[int, ...]:
    """Return contiguous minimax cuts for positive per-layer costs."""

    layer_count = len(weights)
    if not 1 <= num_stages <= layer_count:
        raise ValueError(
            f"num_stages must be in [1, {layer_count}], got {num_stages}"
        )
    prefix = [0]
    for weight in weights:
        prefix.append(prefix[-1] + max(1, int(weight)))
    costs = [[float("inf")] * (layer_count + 1) for _ in range(num_stages + 1)]
    previous = [[-1] * (layer_count + 1) for _ in range(num_stages + 1)]
    costs[0][0] = 0
    for stages in range(1, num_stages + 1):
        for end in range(stages, layer_count + 1):
            for start in range(stages - 1, end):
                candidate = max(costs[stages - 1][start], prefix[end] - prefix[start])
                if candidate < costs[stages][end]:
                    costs[stages][end] = candidate
                    previous[stages][end] = start
    cuts = []
    end = layer_count
    for stages in range(num_stages, 1, -1):
        end = previous[stages][end]
        cuts.append(end)
    return tuple(reversed(cuts))


def _cache_slots(layer: nn.Module) -> int:
    """Count cache entries actually consumed by the decoder forward API.

    ``ResidualBlock.shortcut`` may be a causal convolution, but the upstream
    decoder does not pass a cache to that branch. Counting all Conv3d modules
    therefore overestimates stage-local state and breaks partition validation.
    """

    if isinstance(layer, CausalConv3d):
        return 1
    if isinstance(layer, ResidualBlock):
        return sum(isinstance(item, CausalConv3d) for item in layer.residual)
    if isinstance(layer, Resample):
        return int(layer.mode in {"upsample3d", "downsample3d"})
    return 0


@dataclass(frozen=True)
class WanDecoderStageState:
    slots: tuple[CacheValue, ...] = ()


@dataclass(frozen=True)
class WanDecoderPartition:
    stage_id: int
    logical_names: tuple[str, ...]
    cache_slots: int


def _apply_cached_layer(
    layer: nn.Module,
    value: torch.Tensor,
    cache: FeatureCache,
    cache_index: list[int],
) -> torch.Tensor:
    if isinstance(layer, CausalConv3d):
        index = cache_index[0]
        cached_value = cache[index]
        cache_value = value[:, :, -CACHE_T:].clone()
        if cache_value.shape[2] < CACHE_T and isinstance(cached_value, torch.Tensor):
            cache_value = torch.cat(
                [cached_value[:, :, -1:].to(cache_value.device), cache_value], dim=2
            )
        # The first causal frame must use zero padding, exactly like the
        # original Wan decoder. Passing the current frame as cache here would
        # duplicate it and change the first-frame numerical result.
        value = layer(value, cached_value if isinstance(cached_value, torch.Tensor) else None)
        cache[index] = cache_value
        cache_index[0] += 1
        return value
    if isinstance(layer, (ResidualBlock, Resample)):
        return layer(value, cache, cache_index)
    if isinstance(layer, AttentionBlock):
        return layer(value)
    return layer(value)


class WanDecoderStage(nn.Module):
    """A legal contiguous partition of ``Decoder3d`` with stage-local cache."""

    def __init__(
        self,
        layers: list[nn.Module],
        partition: WanDecoderPartition,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.partition = partition

    def logical_state_dict(self) -> dict[str, torch.Tensor]:
        """Return parameters under stable Wan decoder logical names."""
        result: dict[str, torch.Tensor] = {}
        for logical_name, layer in zip(self.partition.logical_names, self.layers, strict=True):
            for name, value in layer.state_dict().items():
                result[f"decoder.{logical_name}.{name}" if name else f"decoder.{logical_name}"] = value
        return result

    def load_logical_state_dict(self, state: dict[str, torch.Tensor], *, strict: bool = True) -> None:
        """Load a full-Wan logical state subset into this stage."""
        missing: list[str] = []
        unexpected = set(state)
        for logical_name, layer in zip(self.partition.logical_names, self.layers, strict=True):
            local_state = {}
            for name in layer.state_dict():
                key = f"decoder.{logical_name}.{name}" if name else f"decoder.{logical_name}"
                if key in state:
                    local_state[name] = state[key]
                    unexpected.discard(key)
                else:
                    missing.append(key)
            layer.load_state_dict(local_state, strict=False)
        if strict and (missing or unexpected):
            raise RuntimeError(f"stage {self.partition.stage_id} state mismatch: missing={missing}, unexpected={sorted(unexpected)}")

    def initial_state(self) -> WanDecoderStageState:
        return WanDecoderStageState((None,) * self.partition.cache_slots)

    def forward_step(
        self,
        value: torch.Tensor,
        state: WanDecoderStageState,
    ) -> tuple[torch.Tensor, WanDecoderStageState]:
        if not isinstance(value, torch.Tensor) or value.ndim != 5:
            raise ValueError(
                f"stage {self.partition.stage_id} expects a 5D [B,C,T,H,W] activation, "
                f"got {type(value).__name__} with shape {getattr(value, 'shape', None)}"
            )
        if value.shape[2] < 1:
            raise ValueError(
                f"stage {self.partition.stage_id} requires at least one temporal frame"
            )
        if not isinstance(state, WanDecoderStageState):
            raise TypeError(
                f"stage {self.partition.stage_id} expects WanDecoderStageState, "
                f"got {type(state).__name__}"
            )
        if len(state.slots) not in (0, self.partition.cache_slots):
            raise ValueError(
                f"stage {self.partition.stage_id} expected {self.partition.cache_slots} "
                f"cache slots, got {len(state.slots)}"
            )
        cache = FeatureCache(self.partition.cache_slots)
        if state.slots:
            for index, cached in enumerate(state.slots):
                cache[index] = cached

        outputs = []
        for frame in value.split(1, dim=2):
            cache_index = [0]
            activation = frame
            for layer in self.layers:
                activation = _apply_cached_layer(layer, activation, cache, cache_index)
            if cache_index[0] != self.partition.cache_slots:
                raise RuntimeError(
                    f"stage {self.partition.stage_id} consumed {cache_index[0]} cache slots, "
                    f"expected {self.partition.cache_slots}"
                )
            outputs.append(activation)
        return torch.cat(outputs, dim=2), WanDecoderStageState(tuple(cache))


class WanDecoderGraph(nn.Module):
    """A sequence of partitionable Wan decoder stages.

    The graph is also the single-process reference executor. Distributed code
    deploys one ``WanDecoderStage`` per pipeline rank using the same manifest.
    """

    def __init__(self, stages: list[WanDecoderStage]) -> None:
        super().__init__()
        if not stages:
            raise ValueError("a decoder graph needs at least one stage")
        self.stages = nn.ModuleList(stages)

    @staticmethod
    def _flatten(decoder: Decoder3d) -> list[tuple[str, nn.Module]]:
        layers: list[tuple[str, nn.Module]] = [("conv1", decoder.conv1)]
        layers.extend((f"middle.{index}", layer) for index, layer in enumerate(decoder.middle))
        layers.extend((f"upsamples.{index}", layer) for index, layer in enumerate(decoder.upsamples))
        layers.extend((f"head.{index}", layer) for index, layer in enumerate(decoder.head))
        return layers

    @classmethod
    def partition(
        cls,
        decoder: Decoder3d,
        num_stages: int,
        *,
        cuts: tuple[int, ...] | None = None,
    ) -> "WanDecoderGraph":
        if isinstance(num_stages, bool) or not isinstance(num_stages, int):
            raise ValueError("num_stages must be an integer")
        flattened = cls._flatten(decoder)
        if not 1 <= num_stages <= len(flattened):
            raise ValueError(
                f"num_stages must be in [1, {len(flattened)}], got {num_stages}"
            )
        if cuts is None:
            weights = [
                max(1, sum(parameter.numel() * parameter.element_size() for parameter in layer.parameters()))
                for _, layer in flattened
            ]
            cuts = _balanced_partition_cuts(weights, num_stages)
        elif any(isinstance(cut, bool) or not isinstance(cut, int) for cut in cuts):
            raise ValueError(f"cuts must contain integers, got {cuts}")
        if len(cuts) != num_stages - 1:
            raise ValueError(f"expected {num_stages - 1} cuts, got {cuts}")
        boundaries = (0, *cuts, len(flattened))
        if tuple(sorted(set(boundaries))) != boundaries:
            raise ValueError(f"cuts must be strictly increasing, got {cuts}")

        stages = []
        for stage_id, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            entries = flattened[start:end]
            if not entries:
                raise ValueError(f"stage {stage_id} is empty")
            layers = [layer for _, layer in entries]
            cache_slots = sum(_cache_slots(layer) for layer in layers)
            partition = WanDecoderPartition(
                stage_id=stage_id,
                logical_names=tuple(name for name, _ in entries),
                cache_slots=cache_slots,
            )
            stages.append(WanDecoderStage(layers, partition))
        return cls(stages)

    @classmethod
    def streaming_balanced_cuts(
        cls,
        decoder: Decoder3d,
        transformed_input: torch.Tensor,
        items,
        num_stages: int,
    ) -> tuple[int, ...]:
        """Balance stage-local params, checkpointed caches, and activations.

        Temporal backward exposes every chunk boundary cache as a checkpoint
        output. Summing those cache tensors is therefore a better predictor of
        persistent stage memory than decoder parameter size. The largest input
        or output tensor of each logical layer approximates its recompute peak.
        """

        flattened = cls._flatten(decoder)
        single_layer = cls.partition(
            decoder,
            len(flattened),
            cuts=tuple(range(1, len(flattened))),
        )
        states = [
            [stage.initial_state() for _ in range(transformed_input.shape[0])]
            for stage in single_layer.stages
        ]
        cache_bytes = [0] * len(flattened)
        activation_bytes = [0] * len(flattened)
        for item in items:
            value = transformed_input[
                item.batch_index : item.batch_index + 1,
                :,
                item.temporal_start : item.temporal_end,
            ]
            for index, stage in enumerate(single_layer.stages):
                input_bytes = value.numel() * value.element_size()
                value, states[index][item.batch_index] = stage.forward_step(
                    value, states[index][item.batch_index]
                )
                output_bytes = value.numel() * value.element_size()
                activation_bytes[index] = max(
                    activation_bytes[index], input_bytes + output_bytes
                )
                cache_bytes[index] += sum(
                    cached.numel() * cached.element_size()
                    for cached in states[index][item.batch_index].slots
                    if isinstance(cached, torch.Tensor)
                )
        weights = []
        for index, (_, layer) in enumerate(flattened):
            parameter_bytes = sum(
                parameter.numel() * parameter.element_size()
                for parameter in layer.parameters()
            )
            weights.append(
                max(1, parameter_bytes + cache_bytes[index] + activation_bytes[index])
            )
        return _balanced_partition_cuts(weights, num_stages)

    @property
    def manifest(self) -> tuple[WanDecoderPartition, ...]:
        return tuple(stage.partition for stage in self.stages)

    def logical_state_dict(self) -> dict[str, torch.Tensor]:
        """Return one topology-independent decoder state mapping."""

        result: dict[str, torch.Tensor] = {}
        for stage in self.stages:
            stage_state = stage.logical_state_dict()
            overlap = set(result).intersection(stage_state)
            if overlap:
                raise RuntimeError(f"decoder logical state has duplicate keys: {sorted(overlap)}")
            result.update(stage_state)
        return result

    def load_logical_state_dict(
        self, state: dict[str, torch.Tensor], *, strict: bool = True
    ) -> None:
        """Load canonical decoder state into any legal partition topology."""

        expected = set(self.logical_state_dict())
        provided = set(state)
        missing = sorted(expected - provided)
        unexpected = sorted(provided - expected)
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"decoder state mismatch: missing={missing}, unexpected={unexpected}"
            )
        for stage in self.stages:
            stage_keys = set(stage.logical_state_dict())
            stage.load_logical_state_dict(
                {key: state[key] for key in stage_keys if key in state},
                strict=strict,
            )

    def initial_state(self) -> tuple[WanDecoderStageState, ...]:
        return tuple(stage.initial_state() for stage in self.stages)

    def forward_step(
        self,
        value: torch.Tensor,
        state: tuple[WanDecoderStageState, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[WanDecoderStageState, ...]]:
        if not isinstance(value, torch.Tensor) or value.ndim != 5:
            raise ValueError(
                "decoder graph expects a 5D [B,C,T,H,W] activation, "
                f"got {type(value).__name__} with shape {getattr(value, 'shape', None)}"
            )
        if value.shape[2] < 1:
            raise ValueError("decoder graph requires at least one temporal frame")
        if state is None:
            state = self.initial_state()
        if len(state) != len(self.stages):
            raise ValueError(f"expected {len(self.stages)} stage states, got {len(state)}")
        new_state = []
        for stage, stage_state in zip(self.stages, state, strict=True):
            value, stage_state = stage.forward_step(value, stage_state)
            new_state.append(stage_state)
        return value, tuple(new_state)


def take_wan_decoder_stage(
    vae: nn.Module,
    *,
    stage_id: int,
    num_stages: int,
    cuts: tuple[int, ...] | None = None,
    group=None,
) -> tuple[WanDecoderStage, tuple[WanDecoderPartition, ...]]:
    """Move one decoder partition out of a VAE and drop non-owned weights.

    This is intentionally destructive and should be called during distributed
    model construction. ``vae.conv2`` is retained for stage 0 ownership by the
    caller; ``vae.decoder`` is replaced so other stage weights can be released.
    """

    decoder = getattr(vae, "decoder", None)
    local_types_valid = (
        not isinstance(num_stages, bool)
        and isinstance(num_stages, int)
        and not isinstance(stage_id, bool)
        and isinstance(stage_id, int)
    )
    if group is not None:
        import torch.distributed as dist

        group_size = dist.get_world_size(group)
        local_config = (
            num_stages,
            stage_id,
            isinstance(decoder, Decoder3d),
            local_types_valid,
        )
        configs: list[tuple[object, ...] | None] = [None] * group_size
        dist.all_gather_object(configs, local_config, group=group)
        if not all(config is not None and config[3] for config in configs):
            raise ValueError("num_stages and stage_id must be integers on every pipeline rank")
        stage_counts = {config[0] for config in configs if config is not None}
        if len(stage_counts) != 1:
            raise ValueError(
                f"num_stages differs across pipeline ranks: {sorted(stage_counts)}"
            )
        agreed_num_stages = stage_counts.pop()
        if group_size != agreed_num_stages:
            raise ValueError(
                f"pipeline group size {group_size} does not match "
                f"num_stages={agreed_num_stages}"
            )
        invalid_decoder_ranks = [
            rank for rank, config in enumerate(configs) if config is not None and not config[2]
        ]
        if invalid_decoder_ranks:
            raise TypeError(
                "vae.decoder must be a Wan Decoder3d on every rank; "
                f"invalid group ranks={invalid_decoder_ranks}"
            )
        local_manifest = tuple(
            (
                name,
                _cache_slots(layer),
                tuple(tuple(parameter.shape) for parameter in layer.parameters()),
            )
            for name, layer in WanDecoderGraph._flatten(decoder)
        )
        manifests: list[tuple[object, ...] | None] = [None] * group_size
        dist.all_gather_object(manifests, local_manifest, group=group)
        if any(manifest != local_manifest for manifest in manifests):
            raise ValueError("decoder layer manifests differ across pipeline ranks")
        rank = dist.get_rank(group)
        stage_ids = [config[1] for config in configs if config is not None]
        if stage_ids != list(range(group_size)):
            raise ValueError(
                f"stage IDs must match pipeline group ranks, got {stage_ids}"
            )
        if cuts is None and rank == 0:
            reference_graph = WanDecoderGraph.partition(decoder, num_stages)
            cumulative = 0
            generated = []
            for partition in reference_graph.manifest[:-1]:
                cumulative += len(partition.logical_names)
                generated.append(cumulative)
            cuts = tuple(generated)
        payload = [cuts]
        dist.broadcast_object_list(payload, src=dist.get_global_rank(group, 0), group=group)
        cuts = payload[0]
    else:
        if not local_types_valid:
            raise ValueError("num_stages and stage_id must be integers")
        if not isinstance(decoder, Decoder3d):
            raise TypeError("vae.decoder must be a Wan Decoder3d")
        if not 0 <= stage_id < num_stages:
            raise ValueError(f"stage_id {stage_id} is outside [0, {num_stages})")
    graph = WanDecoderGraph.partition(decoder, num_stages, cuts=cuts)
    manifest = graph.manifest
    stage = graph.stages[stage_id]
    vae.decoder = nn.Identity()
    # Decoder-only pipeline ranks do not need encoder weights. Only stage 0
    # owns latent denormalization/conv2 preprocessing.
    vae.encoder = nn.Identity()
    vae.conv1 = nn.Identity()
    if stage_id != 0:
        vae.conv2 = nn.Identity()
    # Do not retain the graph: it owns all other partitions. The selected stage
    # keeps only its own modules alive.
    return stage, manifest
