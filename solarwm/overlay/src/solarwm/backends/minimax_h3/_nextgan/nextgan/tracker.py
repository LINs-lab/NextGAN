"""FP32 scalar potential with exact, differentiable joint AV attention."""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.spectral_norm import SpectralNorm

from .types import FeatureMetadata, PotentialCondition, _batch_rows


@contextmanager
def freeze_spectral_norm(module: nn.Module):
    layers = [layer for layer in module.modules() if hasattr(layer, "weight_u")]
    states = [layer.training for layer in layers]
    try:
        for layer in layers:
            layer.training = False
        yield
    finally:
        for layer, state in zip(layers, states, strict=True):
            layer.training = state


@contextmanager
def freeze_parameters(module: nn.Module):
    parameters = tuple(module.parameters())
    states = tuple(parameter.requires_grad for parameter in parameters)
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, state in zip(parameters, states, strict=True):
            parameter.requires_grad_(state)


def _linear(in_features: int, out_features: int, spectral_norm: bool) -> nn.Linear:
    layer = nn.Linear(in_features, out_features, bias=False)
    return nn.utils.spectral_norm(layer) if spectral_norm else layer


class _JointBlock(nn.Module):
    def __init__(self, width: int, heads: int, mlp_dim: int, spectral_norm: bool, *, attention_backend="math"):

        super().__init__()
        if attention_backend not in {"math", "efficient_sdpa"}:
            raise ValueError("unknown tracker attention backend")
        self.attention_backend = attention_backend
        self.heads = heads
        self.head_dim = width // heads
        self.norm1 = nn.RMSNorm(width, eps=1e-6, elementwise_affine=False)
        self.qkv = _linear(width, 3 * width, spectral_norm)
        self.attention_out = _linear(width, width, spectral_norm)
        self.norm2 = nn.RMSNorm(width, eps=1e-6, elementwise_affine=False)
        self.mlp = nn.Sequential(
            _linear(width, mlp_dim, spectral_norm), nn.SiLU(),
            _linear(mlp_dim, width, spectral_norm),
        )

    def forward(self, hidden: torch.Tensor, valid: torch.Tensor, *,
                usp_parallel_state=None, global_valid=None) -> torch.Tensor:
        batch, length, width = hidden.shape
        qkv = self.qkv(self.norm1(hidden)).reshape(batch, length, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if usp_parallel_state is not None:
            raise ValueError("This trainer uses FSDP without sequence parallelism")
        if self.attention_backend == "efficient_sdpa":
            # The direct vector objective needs first backward for G inputs;
            # scalar potentials still use math for their mixed second derivatives.
            mask = None if bool(valid.all()) else valid[:, None, None, :]
            if query.device.type == "cuda":
                from torch.nn.attention import SDPBackend, sdpa_kernel
                # FP32 memory-efficient attention: do not silently materialize
                # quadratic attention matrices when the fused kernel is missing.
                if mask is not None:
                    # Efficient FP32 bias rows require aligned strides. Pad
                    # ragged key lengths without allocating an N-by-N mask.
                    padding = (-length) % 8
                    if padding:
                        query, key, value = (F.pad(tensor, (0,0,0,padding)) for tensor in (query,key,value))
                    key_valid = F.pad(valid, (0,padding), value=False)
                    mask = query.new_zeros((batch,1,1,length+padding)).masked_fill(~key_valid[:,None,None,:], -torch.inf)
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
                attended = attended[..., :length, :]
            else:
                attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
            attended = attended.transpose(1, 2).reshape(batch, length, width)
        else:
            logits = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
            logits = logits.masked_fill(~valid[:, None, None, :], -torch.inf)
            attention = logits.softmax(dim=-1)
            attended = (attention @ value).transpose(1, 2).reshape(batch, length, width)
        hidden = hidden + self.attention_out(attended)
        hidden = hidden + self.mlp(self.norm2(hidden))
        return torch.where(valid.unsqueeze(-1), hidden, torch.zeros_like(hidden))


class JointPotential(nn.Module):
    """One scalar per sample, summing only valid target AV token energies.

    Feature projection is shared between modalities and lives INSIDE U; field
    targets remain in the frozen input feature dimension. The final zero head
    deliberately has no spectral normalization (SN of a zero matrix is invalid).
    """

    def __init__(
        self,
        feature_dim: int,
        condition_dim: int | None = None,
        *,
        hidden_dim: int = 512,
        depth: int = 2,
        num_heads: int = 8,
        mlp_dim: int = 2048,
        spectral_norm: bool = True,
        max_sequence_length: int = 4096,
        input_activation: bool = False,
        output_norm: bool = True,
        attention_backend: str = "math",
    ):
        super().__init__()
        dimensions = (feature_dim, hidden_dim, depth, num_heads, mlp_dim, max_sequence_length)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in dimensions):
            raise ValueError("potential dimensions and sequence limit must be positive integers")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if condition_dim is not None and (
            isinstance(condition_dim, bool) or not isinstance(condition_dim, int) or condition_dim < 1
        ):
            raise ValueError("condition_dim must be a positive integer")
        self.feature_dim = feature_dim
        self.condition_dim = condition_dim
        self.max_sequence_length = max_sequence_length
        self.input_projection = _linear(feature_dim, hidden_dim, spectral_norm)
        if input_activation:
            self.input_projection = nn.Sequential(self.input_projection,
                nn.RMSNorm(hidden_dim, eps=1e-6, elementwise_affine=False), nn.SiLU())
        self.condition_projection = (
            None if condition_dim is None else _linear(condition_dim, hidden_dim, spectral_norm)
        )
        if input_activation and self.condition_projection is not None:
            self.condition_projection = nn.Sequential(self.condition_projection,
                nn.RMSNorm(hidden_dim, eps=1e-6, elementwise_affine=False), nn.SiLU())
        self.modality_embedding = nn.Embedding(3, hidden_dim)  # video/audio/condition
        self.channel_embedding = nn.Embedding(3, hidden_dim)  # unspecified/left/right
        self.register_buffer("position_frequencies", torch.exp(-math.log(10000.0) * torch.arange(16) / 16), persistent=False)
        self.position_projection = _linear(3 * 2 * 16, hidden_dim, spectral_norm)
        self.blocks = nn.ModuleList([
            _JointBlock(hidden_dim, num_heads, mlp_dim, spectral_norm, attention_backend=attention_backend) for _ in range(depth)
        ])
        self.final_norm = nn.RMSNorm(hidden_dim, eps=1e-6, elementwise_affine=False) if output_norm else nn.Identity()
        self.energy_head = nn.Linear(hidden_dim, 1, bias=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Also usable after to_empty; a strict checkpoint restore must skip it."""
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(getattr(layer, "weight_orig", layer.weight), a=math.sqrt(5))
                if hasattr(layer, "weight_u"):
                    for direction in (layer.weight_u, layer.weight_v):
                        direction.normal_()
                        direction.div_(direction.norm().clamp_min(1e-12))
            elif isinstance(layer, nn.Embedding):
                nn.init.normal_(layer.weight, std=0.02)
        self.reset_non_persistent_buffers()
        self._zero_output_head()

    @torch.no_grad()
    def _zero_output_head(self) -> None:
        nn.init.zeros_(self.energy_head.weight)

    @torch.no_grad()
    def reset_non_persistent_buffers(self) -> None:
        """Rebuild deterministic runtime state after native meta materialization."""
        self.position_frequencies.copy_(torch.exp(
            -math.log(10000.0) * torch.arange(16, device=self.position_frequencies.device) / 16
        ))

    @torch.no_grad()
    def refresh_spectral_norm(self) -> None:
        """Exactly one power-iteration refresh per D microbatch, no activations."""
        for layer in self.modules():
            for hook in layer._forward_pre_hooks.values():
                if isinstance(hook, SpectralNorm):
                    previous = layer.training
                    try:
                        layer.training = True
                        hook(layer, ())
                    finally:
                        layer.training = previous

    def _position_embedding(self, positions: torch.Tensor) -> torch.Tensor:
        phase = positions.detach().float().unsqueeze(-1) * self.position_frequencies
        return self.position_projection(torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2))

    def _encode_tokens(
        self,
        tokens: torch.Tensor,
        metadata: FeatureMetadata,
        condition: PotentialCondition | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, FeatureMetadata]:
        meta = metadata.expanded(tokens)
        if tokens.shape[-1] != self.feature_dim:
            raise ValueError(f"potential expects frozen feature dimension {self.feature_dim}")
        if any(parameter.dtype != torch.float32 for parameter in self.parameters()):
            raise ValueError("JointPotential parameters must remain FP32")
        batch, media_length, _ = tokens.shape
        if isinstance(condition, torch.Tensor):
            condition = PotentialCondition(condition)
        if condition is not None and (
            condition.tokens.ndim != 3 or condition.tokens.shape[0] != batch
            or condition.tokens.shape[-1] != self.condition_dim
        ):
            raise ValueError("condition tokens must be [batch, length, condition_dim]")
        condition_length = 0 if condition is None else condition.tokens.shape[1]
        if media_length + condition_length > self.max_sequence_length:
            raise ValueError("joint sequence (including conditioning and padding) exceeds max_sequence_length")
        with torch.autocast(device_type=tokens.device.type, enabled=False, cache_enabled=False):
            valid = meta.valid_mask
            clean_tokens = torch.where(valid.unsqueeze(-1), tokens.float(), 0.0)
            ids = torch.where(valid, meta.modality_ids, 0)
            channels = torch.where(valid, meta.channel_ids + 1, 0)
            positions = torch.where(valid.unsqueeze(-1), meta.positions, 0.0)
            hidden = (self.input_projection(clean_tokens) + self.modality_embedding(ids)
                      + self.channel_embedding(channels) + self._position_embedding(positions))
            if condition is not None:
                if self.condition_projection is None:
                    raise ValueError("condition tokens require condition_dim at construction")
                cvalid = condition.valid_mask
                if cvalid is None:
                    cvalid = torch.ones(batch, condition_length, device=tokens.device, dtype=torch.bool)
                else:
                    cvalid = _batch_rows(cvalid.to(tokens.device), batch, condition_length, "condition.valid_mask")
                    if cvalid.dtype != torch.bool:
                        raise ValueError("condition.valid_mask must be boolean")
                ctoken = torch.where(cvalid.unsqueeze(-1), condition.tokens.to(tokens.device).float(), 0.0)
                chidden = self.condition_projection(ctoken) + self.modality_embedding.weight[2]
                if condition.positions is not None:
                    cpos = _batch_rows(condition.positions.to(tokens.device), batch, condition_length, "condition.positions", vector=True)
                    if not bool(torch.isfinite(cpos[cvalid]).all()):
                        raise ValueError("valid condition positions must be finite")
                    chidden = chidden + self._position_embedding(torch.where(cvalid.unsqueeze(-1), cpos, 0.0))
                hidden = torch.cat((chidden, hidden), dim=1)
                valid = torch.cat((cvalid, valid), dim=1)
            hidden = torch.where(valid.unsqueeze(-1), hidden, 0.0)
            usp = getattr(self, "_usp_parallel_state", None)
            if usp is not None and int(usp.config.usp_size) > 1:
                raise ValueError("The tracker requires complete token sequences on each rank")
            for block in self.blocks:
                hidden = block(hidden, valid)
            media_hidden = hidden[:, condition_length:]
            return self.final_norm(media_hidden), meta

    def forward(
        self,
        tokens: torch.Tensor,
        metadata: FeatureMetadata,
        condition: PotentialCondition | torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.autocast(device_type=tokens.device.type, enabled=False, cache_enabled=False):
            hidden, meta = self._encode_tokens(tokens, metadata, condition)
            token_energy = self.energy_head(hidden).squeeze(-1)
            return torch.where(meta.valid_mask, token_energy, 0.0).sum(dim=1)
