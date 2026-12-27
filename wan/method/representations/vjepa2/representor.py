"""Frozen Hugging Face V-JEPA 2 representor for TBSM scattering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

from method.representations.clip import FrozenClipRepresentor, ResizeMode

ComputeDtype = Literal["fp32", "bf16", "fp16"]


class VJEPA2Representor(FrozenClipRepresentor):
    """Encode videos into frozen V-JEPA 2 patch tokens ``[B,N,D]``."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        resize_mode: ResizeMode = "stretch",
        clip_batch_size: int = 0,
        num_frames: int | None = None,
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
            from transformers import VJEPA2Model

            model = VJEPA2Model.from_pretrained(
                str(model_path),
                dtype=dtype,
                local_files_only=True,
            )
        else:
            model.to(dtype=dtype)
        if processor is None:
            if model_path is None:
                raise ValueError(
                    "model_path is required when processor is not provided"
                )
            from transformers import VJEPA2VideoProcessor

            processor = VJEPA2VideoProcessor.from_pretrained(
                str(model_path), local_files_only=True
            )

        config = model.config
        model_frames = int(config.frames_per_clip)
        if num_frames is not None:
            model_frames = int(num_frames)

        super().__init__(
            model=model,
            processor=processor,
            num_frames=model_frames,
            input_size=config.crop_size,
            patch_size=config.patch_size,
            tubelet_size=config.tubelet_size,
            feat_dim=config.hidden_size,
            resize_mode=resize_mode,
            clip_batch_size=clip_batch_size,
        )
        processor_size = getattr(processor, "size", None)
        if isinstance(processor_size, dict):
            self.resize_shortest_edge = int(
                processor_size.get("shortest_edge", config.crop_size)
            )
        else:
            self.resize_shortest_edge = int(config.crop_size)

    def _model_input(self, video: torch.Tensor) -> torch.Tensor:
        return video.permute(0, 2, 1, 3, 4)

    def _extract_clip(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.model(
            pixel_values_videos=pixels,
            skip_predictor=True,
        ).last_hidden_state
