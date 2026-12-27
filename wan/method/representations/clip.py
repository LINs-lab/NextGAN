"""Shared fixed-length clip adapter for frozen video representors."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

ResizeMode = Literal["center_crop", "stretch"]


def resize_normalize_frames(
    video: torch.Tensor,
    *,
    input_size: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    resize_mode: ResizeMode,
    resize_shortest_edge: int | None = None,
) -> torch.Tensor:
    """Resize ``[B,C,T,H,W]`` in ``[0,1]`` to normalized ``[B*T,C,S,S]`` frames."""
    if resize_mode not in {"center_crop", "stretch"}:
        raise ValueError(f"Unknown resize_mode={resize_mode!r}")
    b, c, t, h, w = video.shape
    flat = (
        video.float()
        .permute(0, 2, 1, 3, 4)
        .reshape(b * t, c, h, w)
        .clamp(0, 1)
    )
    size = (input_size, input_size)
    if resize_mode == "center_crop":
        edge = resize_shortest_edge if resize_shortest_edge is not None else input_size
        scale = edge / min(h, w)
        size = (round(h * scale), round(w * scale))
    flat = F.interpolate(
        flat, size=size, mode="bilinear", align_corners=False, antialias=True
    )
    if resize_mode == "center_crop":
        top = (flat.shape[-2] - input_size) // 2
        left = (flat.shape[-1] - input_size) // 2
        flat = flat[:, :, top : top + input_size, left : left + input_size]
    return (flat - mean) / std


class FrozenClipRepresentor(nn.Module):
    """Common preprocessing, clipping, microbatching, and token stitching."""

    pad_clips_to_num_frames = False

    def __init__(
        self,
        *,
        model: nn.Module,
        processor: Any,
        num_frames: int,
        input_size: int,
        patch_size: int,
        tubelet_size: int,
        feat_dim: int,
        resize_mode: ResizeMode,
        clip_batch_size: int,
    ) -> None:
        super().__init__()
        if resize_mode not in {"center_crop", "stretch"}:
            raise ValueError(f"Unknown resize_mode={resize_mode!r}")
        self.model = model
        self.num_frames = int(num_frames)
        self.input_size = int(input_size)
        self.resize_shortest_edge = self.input_size
        self.patch_size = int(patch_size)
        self.tubelet_size = int(tubelet_size)
        self.feat_dim = int(feat_dim)
        self.resize_mode = resize_mode
        self.clip_batch_size = int(clip_batch_size)

        mean = torch.as_tensor(processor.image_mean, dtype=torch.float32)
        std = torch.as_tensor(processor.image_std, dtype=torch.float32)
        self.register_buffer("_mean", mean.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", std.view(1, 3, 1, 1), persistent=False)
        self.model.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True):
        return super().train(False)

    def _clips(self, video: torch.Tensor) -> Iterator[tuple[torch.Tensor, int]]:
        for start in range(0, video.shape[2], self.num_frames):
            clip = video[:, :, start : start + self.num_frames]
            keep_tubelets = (
                clip.shape[2] + self.tubelet_size - 1
            ) // self.tubelet_size
            if self.pad_clips_to_num_frames and clip.shape[2] < self.num_frames:
                padding_frames = self.num_frames - clip.shape[2]
            else:
                padding_frames = (-clip.shape[2]) % self.tubelet_size
            if padding_frames:
                padding = clip[:, :, -1:].expand(
                    -1, -1, padding_frames, -1, -1
                )
                clip = torch.cat([clip, padding], dim=2)
            yield clip, keep_tubelets

    def _preprocess(self, video: torch.Tensor) -> torch.Tensor:
        b, _, t, _, _ = video.shape
        flat = resize_normalize_frames(
            video,
            input_size=self.input_size,
            mean=self._mean,
            std=self._std,
            resize_mode=self.resize_mode,
            resize_shortest_edge=self.resize_shortest_edge,
        )
        frames = flat.reshape(b, t, video.shape[1], self.input_size, self.input_size)
        normalized = frames.permute(0, 2, 1, 3, 4)
        return self._model_input(normalized).contiguous()

    def _model_input(self, video: torch.Tensor) -> torch.Tensor:
        return video

    def _extract_clip(self, pixels: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def token_grid_shape(self, video: torch.Tensor) -> tuple[int, int, int]:
        spatial = self.input_size // self.patch_size
        temporal = (
            video.shape[2] + self.tubelet_size - 1
        ) // self.tubelet_size
        return temporal, spatial, spatial

    def extract_tokens(
        self,
        video: torch.Tensor,
        requires_grad: bool,
    ) -> torch.Tensor:
        grid_shape = self.token_grid_shape(video)
        spatial = grid_shape[1]
        temporal_tokens = []
        with torch.set_grad_enabled(requires_grad and torch.is_grad_enabled()):
            for clip, keep_tubelets in self._clips(video):
                clip_grid_t = clip.shape[2] // self.tubelet_size
                chunk_size = self.clip_batch_size or clip.shape[0]
                clip_tokens = []
                for clip_chunk in clip.split(chunk_size, dim=0):
                    pixels = self._preprocess(clip_chunk)
                    tokens_chunk = (
                        checkpoint(self._extract_clip, pixels, use_reentrant=False)
                        if pixels.requires_grad
                        else self._extract_clip(pixels)
                    )
                    tokens_chunk = tokens_chunk.reshape(
                        clip_chunk.shape[0],
                        clip_grid_t,
                        spatial,
                        spatial,
                        self.feat_dim,
                    )
                    clip_tokens.append(tokens_chunk[:, :keep_tubelets])
                temporal_tokens.append(torch.cat(clip_tokens, dim=0))
            tokens = torch.cat(temporal_tokens, dim=1).flatten(1, 3)
        expected = grid_shape[0] * grid_shape[1] * grid_shape[2]
        if tokens.shape[1:] != (expected, self.feat_dim):
            raise RuntimeError(
                f"representor returned {tuple(tokens.shape[1:])}, "
                f"expected {(expected, self.feat_dim)}"
            )
        return tokens
