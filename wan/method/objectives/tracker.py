"""Text-conditioned scattering tracker for video TBSM.

Text and video tokens use joint self-attention conditioning.
"""

from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.spectral_norm import SpectralNorm
from torch.distributed.nn import functional as dist_nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from method.runtime.distributed.attention import ulysses_all_to_all
from method.runtime.distributed.ring_attention import streaming_ring_attention
from method.runtime.cp_ops import context_parallel_mean as _context_parallel_mean


def trim_trailing_masked_text(text_emb, text_mask):
    if text_mask is None or text_mask.shape[1] == 0:
        return text_emb, text_mask
    text_mask = text_mask.to(device=text_emb.device, dtype=torch.bool)
    valid_columns = text_mask.any(dim=0)
    positions = torch.arange(1, text_mask.shape[1] + 1, device=text_mask.device)
    text_len = (positions * valid_columns).amax().item()
    return text_emb[:, :text_len], text_mask[:, :text_len]


@contextmanager
def _freeze_spectral_norm_updates(module: nn.Module):
    cached_layers = getattr(module, "_spectral_norm_layers", None)
    layers = (
        cached_layers() if callable(cached_layers)
        else tuple(layer for layer in module.modules() if hasattr(layer, "weight_u"))
    )
    states = [layer.training for layer in layers]
    try:
        for layer in layers:
            layer.training = False
        yield
    finally:
        for layer, state in zip(layers, states):
            layer.training = state


def _sincos_embedding_1d(
    pos: torch.Tensor, dim: int, max_period: int = 10000
) -> torch.Tensor:
    half_dim = dim // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half_dim, dtype=torch.float32, device=pos.device)
        / half_dim
    )
    args = pos.float().unsqueeze(-1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def _split_3d_embedding_dims(hidden_dim: int) -> tuple[int, int, int]:
    """Split channels across time, row and column sin/cos embeddings."""
    axis_dim = 2 * (hidden_dim // 6)
    return axis_dim, axis_dim, hidden_dim - 2 * axis_dim


def _overlap_length(first, second):
    return max(min(first[1], second[1]) - max(first[0], second[0]), 0)


def _exact_attention(q, k, v, attn_mask=None):
    """Attention primitive that remains differentiable through double backward."""
    logits = torch.matmul(q.float(), k.float().transpose(-2, -1))
    logits = logits * (q.shape[-1] ** -0.5)
    if attn_mask is not None:
        logits = logits.masked_fill(~attn_mask, float("-inf"))
    return torch.matmul(torch.softmax(logits, dim=-1), v.float()).to(q.dtype)


def _redistribute_packed_video_hidden(
    local_hidden,
    *,
    video_count,
    prefix_length,
    packed_local_length,
    group,
):
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    source_local_length = (video_count + world_size - 1) // world_size
    source_start = rank * source_local_length
    source_end = min(source_start + source_local_length, video_count)
    source_interval = (source_start, source_end)

    def destination_interval(destination):
        packed_start = destination * packed_local_length
        packed_end = packed_start + packed_local_length
        return (
            min(max(packed_start - prefix_length, 0), video_count),
            min(max(packed_end - prefix_length, 0), video_count),
        )

    local_destination = destination_interval(rank)
    input_splits = [
        _overlap_length(source_interval, destination_interval(destination))
        for destination in range(world_size)
    ]
    output_splits = [
        _overlap_length(
            (
                source * source_local_length,
                min((source + 1) * source_local_length, video_count),
            ),
            local_destination,
        )
        for source in range(world_size)
    ]
    source_count = source_end - source_start
    destination_count = local_destination[1] - local_destination[0]
    input_tokens = local_hidden[:, :source_count].transpose(0, 1).contiguous()
    output_tokens = local_hidden.new_empty(
        destination_count, local_hidden.shape[0], local_hidden.shape[2]
    )
    redistributed = dist_nn.all_to_all_single(
        output_tokens,
        input_tokens,
        output_split_sizes=output_splits,
        input_split_sizes=input_splits,
        group=group,
    )
    return redistributed.transpose(0, 1), local_destination[0]


@dataclass(frozen=True)
class _JointTokenLayout:
    text_len: int
    video_count: int
    raw_length: int
    padded_length: int
    cp_size: int
    rank: int

    @property
    def enabled(self) -> bool:
        return self.cp_size > 1

    @property
    def local_length(self) -> int:
        return self.padded_length // self.cp_size

    @property
    def local_start(self) -> int:
        return self.rank * self.local_length

    @property
    def local_end(self) -> int:
        return self.local_start + self.local_length

    @property
    def local_video_count(self) -> int:
        return (self.video_count + self.cp_size - 1) // self.cp_size


class TrackerTransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_dim,
        num_heads,
        mlp_ratio=4.0,
        force_math_attention=False,
        context_parallel_backend="ulysses",
        ring_math_attention=True,
        ring_math_query_chunk_size=512,
        ring_math_dtype: str | None = None,
        activation_checkpoint=False,
        checkpoint_query_chunks=False,
    ):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if context_parallel_backend not in {"ulysses", "ring"}:
            raise ValueError(
                f"unknown context_parallel_backend {context_parallel_backend!r}"
            )

        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.force_math_attention = force_math_attention
        self.context_parallel_backend = context_parallel_backend
        self.ring_math_attention = ring_math_attention
        if ring_math_dtype not in {None, "float32", "bfloat16"}:
            raise ValueError(
                "ring_math_dtype must be 'float32', 'bfloat16', or None"
            )
        self.ring_math_dtype = (
            None if ring_math_dtype is None else getattr(torch, ring_math_dtype)
        )
        self.activation_checkpoint = bool(activation_checkpoint)
        if ring_math_query_chunk_size is not None and ring_math_query_chunk_size < 1:
            raise ValueError("ring_math_query_chunk_size must be positive")
        self.ring_math_query_chunk_size = ring_math_query_chunk_size
        self.checkpoint_query_chunks = bool(checkpoint_query_chunks)
        self._cp_group = None

        mlp_dim = int(hidden_dim * mlp_ratio)
        self.norm1 = nn.RMSNorm(hidden_dim, eps=1e-6, elementwise_affine=False)
        self.qkv = nn.utils.spectral_norm(
            nn.Linear(hidden_dim, hidden_dim * 3, bias=False)
        )
        self.proj = nn.utils.spectral_norm(
            nn.Linear(hidden_dim, hidden_dim, bias=False)
        )
        self.norm2 = nn.RMSNorm(hidden_dim, eps=1e-6, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(hidden_dim, mlp_dim, bias=False)),
            nn.SiLU(),
            nn.utils.spectral_norm(nn.Linear(mlp_dim, hidden_dim, bias=False)),
        )

    def set_context_parallel_group(self, group):
        self._cp_group = group

    def _attend(self, q, k, v, key_padding_mask):
        mask = key_padding_mask[:, None, None, :]
        if self.force_math_attention:
            return _exact_attention(q, k, v, mask)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    def _self_attention(self, q, k, v, global_key_mask):
        if self._cp_group is None or dist.get_world_size(self._cp_group) == 1:
            return self._attend(q, k, v, global_key_mask).transpose(1, 2)

        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        if self.context_parallel_backend == "ring":
            return streaming_ring_attention(
                q,
                k,
                v,
                self._cp_group,
                math_attention=self.ring_math_attention,
                key_padding_mask=global_key_mask,
                math_query_chunk_size=self.ring_math_query_chunk_size,
                checkpoint_query_chunks=self.checkpoint_query_chunks,
                double_backward_recompute=getattr(
                    self, "_force_double_backward_recompute", False
                ),
                math_dtype=self.ring_math_dtype,
            )

        q, k, v = (
            ulysses_all_to_all(
                tensor,
                self._cp_group,
                local_sequence_to_local_heads=True,
            )
            for tensor in (q, k, v)
        )
        output = self._attend(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            global_key_mask,
        ).transpose(1, 2)
        return ulysses_all_to_all(
            output,
            self._cp_group,
            local_sequence_to_local_heads=False,
        )

    def forward(self, x, global_key_mask):
        batch, sequence, channels = x.shape
        hidden = self.norm1(x)
        qkv = self.qkv(hidden).reshape(
            batch, sequence, 3, self.num_heads, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        hidden = self._self_attention(q, k, v, global_key_mask)
        x = x + self.proj(hidden.reshape(batch, sequence, channels))
        return x + self.mlp(self.norm2(x))


class TextConditionedTracker(nn.Module):
    """Predict a tracked scattering vector with joint text/video attention.

    Text condition is a sequence ``[B, L, text_dim]`` (e.g. T5 / UMT5 tokens).
    """

    def __init__(
        self,
        text_dim: int,
        feat_dim: int,
        hidden_dim: int = 768,
        time_dim: int = 128,
        depth: int = 4,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        compute_dtype: str = "bf16",
        context_parallel_backend: str = "ulysses",
        ring_math_attention: bool = True,
        ring_math_query_chunk_size: int | None = 512,
        ring_math_dtype: str | None = None,
        activation_checkpoint: bool = False,
        checkpoint_query_chunks: bool = False,
    ):
        super().__init__()
        if text_dim < 1 or feat_dim < 1:
            raise ValueError("text_dim and feat_dim must be positive")
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.compute_dtype = compute_dtype
        self._position_embedding_cache: tuple[tuple, torch.Tensor] | None = None
        self.text_proj = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(text_dim, hidden_dim, bias=False)),
            nn.RMSNorm(hidden_dim, eps=1e-6, elementwise_affine=False),
            nn.SiLU(),
        )
        self.time_mlp = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(time_dim, hidden_dim, bias=False)),
            nn.RMSNorm(hidden_dim, eps=1e-6, elementwise_affine=False),
            nn.SiLU(),
        )
        self.x_proj = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(feat_dim, hidden_dim, bias=False)),
            nn.RMSNorm(hidden_dim, eps=1e-6, elementwise_affine=False),
            nn.SiLU(),
        )
        # Keep this registered name stable: distributed model and optimizer
        # checkpoints use parameter FQNs rooted at ``spatial_blocks``.
        self.spatial_blocks = nn.ModuleList(
            [
                TrackerTransformerBlock(
                    hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    force_math_attention=False,
                    context_parallel_backend=context_parallel_backend,
                    ring_math_attention=ring_math_attention,
                    ring_math_query_chunk_size=ring_math_query_chunk_size,
                    ring_math_dtype=ring_math_dtype,
                    activation_checkpoint=activation_checkpoint,
                    checkpoint_query_chunks=checkpoint_query_chunks,
                )
                for _ in range(depth)
            ]
        )
        self.type_embeddings = nn.Parameter(torch.zeros(3, hidden_dim))
        self.out_proj = nn.Linear(hidden_dim, feat_dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self._cp_group = None

    def clear_spectral_norm_cache(self) -> None:
        """Call after changing modules or adding/removing spectral-norm hooks.

        Cache ordinary tuples, not ModuleLists, to preserve checkpoint names.
        Device/dtype moves and train/eval changes do not change membership.
        """
        self.__dict__.pop("_spectral_norm_cache", None)

    def _spectral_norm_layers(self) -> tuple[nn.Module, ...]:
        return self._spectral_norm_entries()[0]

    def _spectral_norm_entries(self):
        cache = self.__dict__.get("_spectral_norm_cache")
        if cache is None:
            layers = tuple(layer for layer in self.modules() if hasattr(layer, "weight_u"))
            hooks = tuple(
                (layer, hook)
                for layer in layers
                for hook in layer._forward_pre_hooks.values()
                if isinstance(hook, SpectralNorm)
            )
            cache = (layers, hooks)
            self.__dict__["_spectral_norm_cache"] = cache
        return cache

    def set_context_parallel_group(self, group) -> None:
        # CP=1 is exactly the non-CP execution path.  Normalize it here so
        # every downstream component observes one canonical representation.
        if group is not None and dist.get_world_size(group) <= 1:
            group = None
        self._cp_group = group
        for block in self.spatial_blocks:
            block.set_context_parallel_group(group)

    def _joint_layout(self, text_len: int, video_count: int) -> _JointTokenLayout:
        cp_size = 1 if self._cp_group is None else dist.get_world_size(self._cp_group)
        raw_length = text_len + video_count + 1
        padded_length = math.ceil(raw_length / cp_size) * cp_size
        rank = 0 if cp_size == 1 else dist.get_rank(self._cp_group)
        return _JointTokenLayout(
            text_len,
            video_count,
            raw_length,
            padded_length,
            cp_size,
            rank,
        )

    def _encode_tokens(
        self,
        text_emb,
        x_cond,
        t,
        text_mask,
        *,
        token_grid_shape,
    ):
        text_len = text_emb.shape[1]
        video_count = math.prod(token_grid_shape)
        dtype = next(self.parameters()).dtype
        batch = x_cond.shape[0]
        text_emb = text_emb.to(dtype=dtype)
        t = t.to(dtype=dtype)
        if text_mask is None:
            text_mask = torch.ones(
                batch, text_len, device=x_cond.device, dtype=torch.bool
            )
        else:
            text_mask = text_mask.to(device=x_cond.device, dtype=torch.bool)

        layout = self._joint_layout(text_len, video_count)
        # Callers pass Wan's raw scheduler timestep (normally 0..1000).
        # Keep this scale explicit instead of silently multiplying a
        # normalized value by 1000 inside the tracker.
        time_embedding = _sincos_embedding_1d(t.reshape(-1), self.time_dim)
        time_hidden = (
            self.time_mlp(time_embedding).unsqueeze(1) + self.type_embeddings[1]
        )

        if layout.enabled:
            if x_cond.shape[1] == video_count:
                padding = layout.local_video_count * layout.cp_size - video_count
                if padding:
                    x_cond = F.pad(x_cond, (0, 0, 0, padding))
                x_cond = x_cond.chunk(layout.cp_size, dim=1)[layout.rank]
            elif x_cond.shape[1] != layout.local_video_count:
                raise ValueError(
                    f"joint tracker expected {video_count} global or "
                    f"{layout.local_video_count} padded-local video tokens, got "
                    f"{x_cond.shape[1]}"
                )
            text_start = min(layout.local_start, text_len)
            text_end = min(layout.local_end, text_len)
            text_emb = text_emb[:, text_start:text_end]
        elif x_cond.shape[1] != video_count:
            raise ValueError(
                f"joint tracker expected {video_count} video tokens, got "
                f"{x_cond.shape[1]}"
            )

        local_text_hidden = self.text_proj(text_emb) + self.type_embeddings[0]
        local_video_query = x_cond.to(dtype=dtype)
        local_video_hidden = self.x_proj(local_video_query)
        if layout.enabled:
            video_hidden, video_index_start = _redistribute_packed_video_hidden(
                local_video_hidden,
                video_count=video_count,
                prefix_length=text_len + 1,
                packed_local_length=layout.local_length,
                group=self._cp_group,
            )
        else:
            video_hidden, video_index_start = local_video_hidden, 0

        positions = self._position_embedding(
            token_grid_shape, video_hidden.device, video_hidden.dtype
        )
        video_hidden = video_hidden + self.type_embeddings[2] + positions[
            :, video_index_start : video_index_start + video_hidden.shape[1]
        ]
        if layout.enabled:
            segments = [local_text_hidden]
            if layout.local_start <= text_len < layout.local_end:
                segments.append(time_hidden)
            segments.append(video_hidden)
            if (padding := layout.local_length - sum(x.shape[1] for x in segments)) > 0:
                segments.append(
                    local_video_hidden.new_zeros(batch, padding, self.hidden_dim)
                )
            hidden = torch.cat(segments, dim=1)
            # Keep all replicated conditioning parameters in every rank's
            # autograd graph without injecting a surrogate gradient.  This
            # makes collective/recompute graphs structurally consistent while
            # preserving the exact joint-attention derivative.
            hidden = hidden + 0.0 * (local_text_hidden.sum() + time_hidden.sum())
        else:
            hidden = torch.cat((local_text_hidden, time_hidden, video_hidden), dim=1)

        key_mask = torch.cat(
            (
                text_mask,
                torch.ones(
                    batch,
                    1 + video_count,
                    device=x_cond.device,
                    dtype=torch.bool,
                ),
                torch.zeros(
                    batch,
                    layout.padded_length - layout.raw_length,
                    device=x_cond.device,
                    dtype=torch.bool,
                ),
            ),
            dim=1,
        )
        for block in self.spatial_blocks:
            # Frozen generator-side tracker replays run in eval mode so that
            # spectral-normalization buffers are not updated.  They still need
            # activation checkpointing: the Wan graph already occupies almost
            # the whole H200, and retaining a full FP32 tracker block is enough
            # to OOM.  An explicit force flag therefore takes precedence over
            # the module training flag, while the configured checkpoint option
            # keeps its original train-only behavior.
            force_checkpoint = getattr(self, "_force_activation_checkpoint", False)
            if (
                (force_checkpoint or (block.activation_checkpoint and self.training))
                and torch.is_grad_enabled()
            ):
                hidden = activation_checkpoint(
                    block,
                    hidden,
                    key_mask,
                    use_reentrant=False,
                )
            else:
                hidden = block(hidden, key_mask)
        if layout.enabled:
            video_start = text_len + 1
            first = max(video_start - layout.local_start, 0)
            last = min(
                video_start + video_count - layout.local_start,
                layout.local_length,
            )
            return hidden[:, first:last]
        return hidden[:, text_len + 1 : text_len + 1 + video_count]

    @property
    def is_context_parallel_enabled(self) -> bool:
        return self._cp_group is not None and dist.get_world_size(self._cp_group) > 1

    def _position_embedding(
        self,
        grid_shape: tuple[int, int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Factorized absolute 3D sin/cos positions in T-major order."""
        cache_key = (grid_shape, device, dtype)
        if self._position_embedding_cache is not None:
            cached_key, cached = self._position_embedding_cache
            if cached_key == cache_key:
                return cached
        grid_t, grid_y, grid_x = torch.meshgrid(
            torch.arange(grid_shape[0], device=device, dtype=torch.float32),
            torch.arange(grid_shape[1], device=device, dtype=torch.float32),
            torch.arange(grid_shape[2], device=device, dtype=torch.float32),
            indexing="ij",
        )
        dim_t, dim_y, dim_x = _split_3d_embedding_dims(self.hidden_dim)
        pos_embed = torch.cat(
            [
                _sincos_embedding_1d(grid_t.reshape(-1), dim_t),
                _sincos_embedding_1d(grid_y.reshape(-1), dim_y),
                _sincos_embedding_1d(grid_x.reshape(-1), dim_x),
            ],
            dim=-1,
        )

        result = pos_embed.to(dtype=dtype).unsqueeze(0)
        self._position_embedding_cache = (cache_key, result)
        return result

    def _apply(self, fn, recurse: bool = True):
        # Device/dtype transforms invalidate tensors held outside state_dict.
        self._position_embedding_cache = None
        return super()._apply(fn, recurse=recurse)

    def forward(
        self,
        text_emb: torch.Tensor,
        x_cond: torch.Tensor,
        t: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        *,
        token_grid_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        """
        Args:
            text_emb: [B, L, text_dim] text token sequence
            x_cond: [B, N, feat_dim] tracker query tokens
            t: [B] raw Wan/RCM timesteps in [0, 1000]
            text_mask: optional [B, L] mask where true marks valid text tokens
            token_grid_shape: ``(T,H,W)`` grid for this clip
        """
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.compute_dtype == "bf16" and x_cond.is_cuda
            else nullcontext()
        )
        with autocast:
            hidden_tokens = self._encode_tokens(
                text_emb,
                x_cond,
                t,
                text_mask,
                token_grid_shape=token_grid_shape,
            )
            return self.out_proj(hidden_tokens)


class TextConditionedEnergyTracker(TextConditionedTracker):
    """Return one scalar potential per video while preserving the TBSM trunk."""

    def __init__(
        self, *args, force_math_attention: bool = False,
        energy_reduction: str = "mean", **kwargs,
    ):
        if energy_reduction not in {"sum", "mean"}:
            raise ValueError("energy_reduction must be sum or mean")
        self.energy_reduction = energy_reduction
        super().__init__(
            *args,
            **kwargs,
        )
        if force_math_attention:
            for block in self.spatial_blocks:
                block.force_math_attention = True
        self.potential_head = nn.Sequential(
            nn.utils.spectral_norm(
                nn.Linear(self.feat_dim, self.hidden_dim, bias=False)
            ),
            nn.RMSNorm(self.hidden_dim, eps=1e-6, elementwise_affine=False),
            nn.SiLU(),
            nn.utils.spectral_norm(
                nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            ),
            nn.RMSNorm(self.hidden_dim, eps=1e-6, elementwise_affine=False),
            nn.SiLU(),
            nn.utils.spectral_norm(nn.Linear(self.hidden_dim, 1, bias=False)),
        )

    @torch.no_grad()
    def refresh_spectral_norm(self) -> None:
        """Refresh the SN weights/buffers without evaluating token activations.

        Every SN layer in this energy tracker is visited exactly once by its
        forward, including projections of empty CP text shards. Invoke the
        same PyTorch pre-hooks with the same autocast policy so power-iteration
        counts, per-layer training flags and normalized weights are preserved.
        This is specific to this tracker, not arbitrary conditional networks.
        """
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.compute_dtype == "bf16" and next(self.parameters()).is_cuda
            else nullcontext()
        )
        with autocast:
            for layer, hook in self._spectral_norm_entries()[1]:
                hook(layer, ())

    def forward(
        self,
        text_emb: torch.Tensor,
        x_cond: torch.Tensor,
        t: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        *,
        token_grid_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.compute_dtype == "bf16" and x_cond.is_cuda
            else nullcontext()
        )
        with autocast:
            hidden_tokens = self._encode_tokens(
                text_emb,
                x_cond,
                t,
                text_mask,
                token_grid_shape=token_grid_shape,
            )
            predicted_field = self.out_proj(hidden_tokens)
            token_energy = self.potential_head(predicted_field)
            token_energy = token_energy.squeeze(-1)
            # Packed hidden tokens exclude CP padding. Accumulate energy in FP32.
            energy = token_energy.float().sum(dim=1)
            if self.energy_reduction == "mean":
                energy = energy / math.prod(token_grid_shape)
            if self.is_context_parallel_enabled:
                # Rank averaging reconstructs the global potential; the matching
                # VJP removes this replication factor before comparing fields.
                energy = energy * dist.get_world_size(self._cp_group)
            return energy


class RecomputeGeneratorEnergyFunction(torch.autograd.Function):
    """Rebuild the frozen tracker VJP before entering the Wan graph.

    Generator training needs only dE/d(fake_tokens); tracker parameters are
    frozen for this closure.  Keeping that derivative behind a custom boundary
    prevents tracker attention's saved-tensor hooks from overlapping Wan's
    selective-checkpoint replay.
    """

    @staticmethod
    def forward(
        ctx,
        fake_tokens,
        text_emb,
        t,
        text_mask,
        discriminator,
        token_grid_shape,
    ):
        energy = discriminator.energy(
            fake_tokens,
            text_emb,
            t,
            text_mask,
            token_grid_shape=token_grid_shape,
        )
        ctx.save_for_backward(fake_tokens, text_emb, t)
        ctx.text_mask = text_mask
        ctx.discriminator = discriminator
        ctx.token_grid_shape = token_grid_shape
        return energy

    @staticmethod
    def backward(ctx, grad_output):
        fake_tokens, text_emb, t = ctx.saved_tensors
        tracker = ctx.discriminator.tracker
        with torch.enable_grad(), _freeze_spectral_norm_updates(tracker):
            previous_checkpoint = getattr(
                tracker, "_force_activation_checkpoint", False
            )
            tracker._force_activation_checkpoint = True
            query = fake_tokens.detach().requires_grad_(True)
            try:
                energy = ctx.discriminator.energy(
                    query,
                    text_emb,
                    t,
                    ctx.text_mask,
                    token_grid_shape=ctx.token_grid_shape,
                )
                query_grad = torch.autograd.grad(
                    energy, query, grad_output, allow_unused=False
                )[0]
            finally:
                tracker._force_activation_checkpoint = previous_checkpoint
        return query_grad, None, None, None, None, None


def _nextgan_residual(
    gradient: torch.Tensor,
    target: torch.Tensor,
    tracker: nn.Module,
    token_grid_shape: tuple[int, int, int],
) -> tuple[torch.Tensor, int]:
    cp_size = 1
    cp_rank = 0
    if getattr(tracker, "is_context_parallel_enabled", False):
        cp_size = dist.get_world_size(tracker._cp_group)
        cp_rank = dist.get_rank(tracker._cp_group)
    residual = gradient.float() / cp_size - target.float()
    # CP shards may contain a padded suffix, which is not part of x.
    positions = torch.arange(gradient.shape[1], device=gradient.device)
    valid = positions + cp_rank * gradient.shape[1] < math.prod(token_grid_shape)
    return residual * valid[None, :, None], cp_size


class _RecomputeNextGANBase(torch.autograd.Function):
    """Shared implementation for the NextGAN gradient-matching VJP."""


    @staticmethod
    def _forward(
        ctx,
        target,
        mixed_tokens,
        text_emb,
        t,
        text_mask,
        discriminator,
        token_grid_shape,
        *params,
    ):
        """Recompute the gradient-matching objective for a required target."""
        tracker = discriminator.tracker
        with torch.enable_grad(), _freeze_spectral_norm_updates(tracker):
            previous_checkpoint = getattr(tracker, "_force_activation_checkpoint", False)
            ring_blocks = tuple(getattr(tracker, "spatial_blocks", ()))
            previous_double_recompute = tuple(
                getattr(block, "_force_double_backward_recompute", False)
                for block in ring_blocks
            )
            tracker._force_activation_checkpoint = True
            for block in ring_blocks:
                block._force_double_backward_recompute = True
            query = mixed_tokens.detach().requires_grad_(True)
            try:
                energy = discriminator.energy(
                    query,
                    text_emb,
                    t,
                    text_mask,
                    token_grid_shape=token_grid_shape,
                )
                energy = _context_parallel_mean(
                    energy, getattr(tracker, "_cp_group", None)
                )
                gradient = torch.autograd.grad(energy.sum(), query)[0]
                residual, cp_size = _nextgan_residual(
                    gradient, target, tracker, token_grid_shape
                )
                elements = math.prod(token_grid_shape) * residual.shape[-1]
                penalty = (
                    cp_size * residual.square().flatten(1).sum(1)
                    / elements
                )
            finally:
                tracker._force_activation_checkpoint = previous_checkpoint
                for block, previous in zip(
                    ring_blocks, previous_double_recompute, strict=True
                ):
                    block._force_double_backward_recompute = previous
        ctx.save_for_backward(mixed_tokens, text_emb, t, target)
        ctx.text_mask = text_mask
        ctx.discriminator = discriminator
        ctx.token_grid_shape = token_grid_shape
        ctx.params = params
        return penalty.detach()

    @staticmethod
    def backward(ctx, grad_output):
        mixed_tokens, text_emb, t, target = ctx.saved_tensors
        tracker = ctx.discriminator.tracker
        with torch.enable_grad(), _freeze_spectral_norm_updates(tracker):
            previous_checkpoint = getattr(tracker, "_force_activation_checkpoint", False)
            ring_blocks = tuple(getattr(tracker, "spatial_blocks", ()))
            previous_double_recompute = tuple(
                getattr(block, "_force_double_backward_recompute", False)
                for block in ring_blocks
            )
            tracker._force_activation_checkpoint = True
            for block in ring_blocks:
                block._force_double_backward_recompute = True
            query = mixed_tokens.detach().requires_grad_(True)
            try:
                energy = ctx.discriminator.energy(
                    query,
                    text_emb,
                    t,
                    ctx.text_mask,
                    token_grid_shape=ctx.token_grid_shape,
                )
                energy = _context_parallel_mean(
                    energy, getattr(tracker, "_cp_group", None)
                )
                gradient = torch.autograd.grad(
                    energy.sum(), query, create_graph=True
                )[0]
                # Inputs are detached. A parameter VJP with detached weights
                # avoids constructing an unnecessary input-Hessian graph.
                residual, _ = _nextgan_residual(
                    gradient.detach(), target, tracker, ctx.token_grid_shape
                )
                elements = math.prod(ctx.token_grid_shape) * residual.shape[-1]
                grad_weight = (
                    2.0 * residual * grad_output.reshape(-1, 1, 1).float() / elements
                ).to(dtype=gradient.dtype)
                param_grads = torch.autograd.grad(
                    gradient,
                    ctx.params,
                    grad_outputs=grad_weight,
                    allow_unused=True,
                )
            finally:
                tracker._force_activation_checkpoint = previous_checkpoint
                for block, previous in zip(
                    ring_blocks, previous_double_recompute, strict=True
                ):
                    block._force_double_backward_recompute = previous
        return (None, None, None, None, None, None, *param_grads)


class RecomputeNextGANFunction(_RecomputeNextGANBase):
    """Match the input gradient to a detached displacement with recomputation."""

    @staticmethod
    def forward(
        ctx,
        target,
        mixed_tokens,
        text_emb,
        t,
        text_mask,
        discriminator,
        token_grid_shape,
        *params,
    ):
        return _RecomputeNextGANBase._forward(
            ctx, target.detach(), mixed_tokens, text_emb, t, text_mask,
            discriminator, token_grid_shape, *params,
        )

    @staticmethod
    def backward(ctx, grad_output):
        return (None, *_RecomputeNextGANBase.backward(ctx, grad_output))
