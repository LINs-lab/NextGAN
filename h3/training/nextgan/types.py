"""Tensor contracts shared by the sampler, frozen representor and potential."""

from __future__ import annotations

from dataclasses import dataclass

import torch

VIDEO = 0
AUDIO = 1


@dataclass(frozen=True)
class JointAVState:
    video: torch.Tensor
    audio: torch.Tensor

    def detach(self) -> JointAVState:
        return JointAVState(self.video.detach(), self.audio.detach())

    def to(self, *args, **kwargs) -> JointAVState:
        return JointAVState(self.video.to(*args, **kwargs), self.audio.to(*args, **kwargs))


def _batch_rows(value: torch.Tensor, batch: int, length: int, name: str, *, vector: bool = False) -> torch.Tensor:
    tail = (length, 3) if vector else (length,)
    if tuple(value.shape) == tail:
        return value.unsqueeze(0).expand(batch, *tail)
    if tuple(value.shape) == (batch, *tail):
        return value
    raise ValueError(f"{name} must have shape {tail} or {(batch, *tail)}, got {tuple(value.shape)}")


@dataclass(frozen=True)
class FeatureMetadata:
    """Only target media tokens; conditioning tokens have a separate contract.

    Modality IDs are VIDEO=0 / AUDIO=1, not H3's packed token tags. Positions
    retain the codec's (time, height, width) coordinates. channel_ids are -1
    for non-audio/unspecified channels and 0/1 for left/right audio.
    """

    modality_ids: torch.Tensor
    positions: torch.Tensor
    valid_mask: torch.Tensor
    channel_ids: torch.Tensor | None = None

    def expanded(self, tokens: torch.Tensor) -> FeatureMetadata:
        if tokens.ndim != 3 or min(tokens.shape) < 1:
            raise ValueError("feature tokens must have nonempty [batch, tokens, channels] shape")
        batch, length, _ = tokens.shape
        ids = _batch_rows(self.modality_ids.to(tokens.device), batch, length, "modality_ids")
        positions = _batch_rows(self.positions.to(tokens.device), batch, length, "positions", vector=True)
        valid = _batch_rows(self.valid_mask.to(tokens.device), batch, length, "valid_mask")
        if valid.dtype != torch.bool:
            raise ValueError("valid_mask must be boolean")
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("modality_ids must be integer VIDEO/AUDIO IDs")
        if bool((valid & (ids != VIDEO) & (ids != AUDIO)).any()):
            raise ValueError("valid media tokens must have VIDEO=0 or AUDIO=1 modality IDs")
        if bool((valid.sum(dim=1) == 0).any()):
            raise ValueError("each sample requires at least one valid media token")
        if not bool(torch.isfinite(positions[valid]).all()):
            raise ValueError("valid media positions must be finite")
        channels = self.channel_ids
        if channels is None:
            channels = torch.full_like(ids, -1)
        else:
            channels = _batch_rows(channels.to(tokens.device), batch, length, "channel_ids")
        if channels.dtype not in (torch.int32, torch.int64):
            raise ValueError("channel_ids must be integer -1/0/1 values")
        if bool((valid & ((channels < -1) | (channels > 1))).any()):
            raise ValueError("channel_ids must be -1 (unspecified), 0 (left), or 1 (right)")
        return FeatureMetadata(ids.long(), positions, valid, channels.long())

    def to(self, device: torch.device | str) -> FeatureMetadata:
        return FeatureMetadata(
            self.modality_ids.to(device), self.positions.to(device), self.valid_mask.to(device),
            None if self.channel_ids is None else self.channel_ids.to(device),
        )


@dataclass(frozen=True)
class JointFeatures:
    tokens: torch.Tensor
    metadata: FeatureMetadata

    def detach(self) -> JointFeatures:
        return JointFeatures(self.tokens.detach(), self.metadata)

    def to(self, *args, **kwargs) -> JointFeatures:
        tokens = self.tokens.to(*args, **kwargs)
        return JointFeatures(tokens, self.metadata.to(tokens.device))


@dataclass(frozen=True)
class PotentialCondition:
    """Fixed cached Qwen tokens, including the encoded image conditioning."""

    tokens: torch.Tensor
    valid_mask: torch.Tensor | None = None
    positions: torch.Tensor | None = None

    def detach(self) -> PotentialCondition:
        return PotentialCondition(
            self.tokens.detach(),
            None if self.valid_mask is None else self.valid_mask.detach(),
            None if self.positions is None else self.positions.detach(),
        )

    def to(self, device: torch.device | str) -> PotentialCondition:
        return PotentialCondition(
            self.tokens.to(device),
            None if self.valid_mask is None else self.valid_mask.to(device),
            None if self.positions is None else self.positions.to(device),
        )


@dataclass(frozen=True)
class ObjectiveResult:
    loss: torch.Tensor
    metrics: dict[str, torch.Tensor]
