"""Frozen Hugging Face VideoMAE representor for TBSM."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

from method.representations.clip import FrozenClipRepresentor, ResizeMode

ComputeDtype = Literal["fp32", "bf16", "fp16"]


class VideoMAERepresentor(FrozenClipRepresentor):
    """Encode videos into frozen VideoMAE patch tokens ``[B,N,D]``."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        resize_mode: ResizeMode = "stretch",
        clip_batch_size: int = 0,
        compute_dtype: ComputeDtype = "fp32",
        *,
        model: nn.Module | None = None,
        processor: Any | None = None,
    ) -> None:
        dtype = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }.get(compute_dtype)
        if dtype is None:
            raise ValueError("compute_dtype must be 'fp32', 'bf16', or 'fp16'")
        if model is None:
            if model_path is None:
                raise ValueError("model_path is required when model is not provided")
            from transformers import VideoMAEModel

            try:
                from transformers import VideoMAEVideoProcessor as VideoMAEProcessor
            except ImportError:
                # transformers>=4.57 exposes the same preprocessing contract
                # through VideoMAEImageProcessor instead of VideoMAEVideoProcessor.
                from transformers import VideoMAEImageProcessor as VideoMAEProcessor

            model = VideoMAEModel.from_pretrained(str(model_path))
            processor = VideoMAEProcessor.from_pretrained(str(model_path))
        if processor is None:
            raise ValueError("processor is required when model is provided")
        model.to(dtype=dtype)
        self.compute_dtype = dtype
        config = model.config
        super().__init__(
            model=model,
            processor=processor,
            num_frames=config.num_frames,
            input_size=config.image_size,
            patch_size=config.patch_size,
            tubelet_size=config.tubelet_size,
            feat_dim=config.hidden_size,
            resize_mode=resize_mode,
            clip_batch_size=clip_batch_size,
        )

    def _model_input(self, video: torch.Tensor) -> torch.Tensor:
        return video.permute(0, 2, 1, 3, 4)

    def _extract_clip(self, pixels: torch.Tensor) -> torch.Tensor:
        pixels = pixels.to(dtype=self.compute_dtype)
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=self.compute_dtype)
            if pixels.is_cuda and self.compute_dtype != torch.float32
            else nullcontext()
        )
        with autocast_context:
            embeddings_module = self.model.embeddings
            embeddings = embeddings_module.patch_embeddings(pixels)
            positions = embeddings_module.position_embeddings[
                :, : embeddings.shape[1]
            ]
            embeddings = embeddings + positions.detach().to(
                device=embeddings.device,
                dtype=embeddings.dtype,
            )
            sequence = self.model.encoder(embeddings).last_hidden_state
            if self.model.layernorm is not None:
                sequence = self.model.layernorm(sequence)
            return sequence
