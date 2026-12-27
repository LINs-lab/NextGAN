"""Frozen DINOv3 image encoder applied frame-by-frame to videos."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch
from method.representations.clip import ResizeMode, resize_normalize_frames
from torch import nn
from torch.utils.checkpoint import checkpoint

ComputeDtype = Literal["fp32", "bf16", "fp16"]

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _convert_original_vit_state_dict(
    state: dict[str, torch.Tensor],
    *,
    depth: int,
) -> dict[str, torch.Tensor]:
    """Convert Meta's original DINOv3 ViT checkpoint to Transformers keys."""
    converted = {
        "embeddings.cls_token": state["cls_token"],
        "embeddings.mask_token": state["mask_token"].reshape(1, 1, -1),
        "embeddings.register_tokens": state["storage_tokens"],
        "embeddings.patch_embeddings.weight": state["patch_embed.proj.weight"],
        "embeddings.patch_embeddings.bias": state["patch_embed.proj.bias"],
        "norm.weight": state["norm.weight"],
        "norm.bias": state["norm.bias"],
    }
    for index in range(depth):
        source = f"blocks.{index}"
        target = f"layer.{index}"
        converted[f"{target}.norm1.weight"] = state[f"{source}.norm1.weight"]
        converted[f"{target}.norm1.bias"] = state[f"{source}.norm1.bias"]
        q_weight, k_weight, v_weight = state[f"{source}.attn.qkv.weight"].chunk(3)
        q_bias, _, v_bias = state[f"{source}.attn.qkv.bias"].chunk(3)
        converted[f"{target}.attention.q_proj.weight"] = q_weight
        converted[f"{target}.attention.q_proj.bias"] = q_bias
        converted[f"{target}.attention.k_proj.weight"] = k_weight
        converted[f"{target}.attention.v_proj.weight"] = v_weight
        converted[f"{target}.attention.v_proj.bias"] = v_bias
        converted[f"{target}.attention.o_proj.weight"] = state[
            f"{source}.attn.proj.weight"
        ]
        converted[f"{target}.attention.o_proj.bias"] = state[
            f"{source}.attn.proj.bias"
        ]
        converted[f"{target}.layer_scale1.lambda1"] = state[f"{source}.ls1.gamma"]
        converted[f"{target}.norm2.weight"] = state[f"{source}.norm2.weight"]
        converted[f"{target}.norm2.bias"] = state[f"{source}.norm2.bias"]
        converted[f"{target}.mlp.up_proj.weight"] = state[
            f"{source}.mlp.fc1.weight"
        ]
        converted[f"{target}.mlp.up_proj.bias"] = state[f"{source}.mlp.fc1.bias"]
        converted[f"{target}.mlp.down_proj.weight"] = state[
            f"{source}.mlp.fc2.weight"
        ]
        converted[f"{target}.mlp.down_proj.bias"] = state[f"{source}.mlp.fc2.bias"]
        converted[f"{target}.layer_scale2.lambda1"] = state[f"{source}.ls2.gamma"]
    return converted


def _load_original_vitb16(checkpoint_path: Path) -> nn.Module:
    """Load the released DINOv3 ViT-B/16 ``.pth`` checkpoint strictly."""
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if state["patch_embed.proj.weight"].shape != (768, 3, 16, 16):
        raise ValueError(f"{checkpoint_path} is not a DINOv3 ViT-B/16 checkpoint")
    config = DINOv3ViTConfig(
        image_size=224,
        patch_size=16,
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_register_tokens=4,
    )
    model = DINOv3ViTModel(config)
    converted = _convert_original_vit_state_dict(state, depth=12)
    model.load_state_dict(converted, strict=True, assign=True)
    return model


class DINOv3Representor(nn.Module):
    """Extract per-frame DINOv3 patch tokens and concatenate them in time.

    Input is ``[B,3,T,H,W]`` in ``[0,1]``; output is ``[B,T*(S/P)^2,D]``.
    The CLS token and optional register tokens are omitted.
    """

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
        super().__init__()
        if resize_mode not in {"center_crop", "stretch"}:
            raise ValueError(f"Unknown resize_mode={resize_mode!r}")
        dtype = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }.get(compute_dtype)
        if dtype is None:
            raise ValueError("compute_dtype must be 'fp32', 'bf16', or 'fp16'")
        original_checkpoint = False
        if model is None:
            if model_path is None:
                raise ValueError("model_path is required when model is not provided")
            model_path = Path(model_path)
            original_checkpoint = model_path.suffix.lower() in {".pth", ".pt"}
            if original_checkpoint:
                model = _load_original_vitb16(model_path)
            else:
                from transformers import DINOv3ViTModel

                model = DINOv3ViTModel.from_pretrained(
                    str(model_path), local_files_only=True
                )
        if processor is None:
            if original_checkpoint:
                mean, std = _IMAGENET_MEAN, _IMAGENET_STD
            elif model_path is None:
                raise ValueError("processor is required when model is provided")
            else:
                from transformers import AutoImageProcessor

                processor = AutoImageProcessor.from_pretrained(
                    str(model_path), local_files_only=True
                )
                mean, std = processor.image_mean, processor.image_std
        else:
            mean, std = processor.image_mean, processor.image_std
        model.to(dtype=dtype)
        self.model = model
        self.compute_dtype = dtype
        self.resize_mode = resize_mode
        self.clip_batch_size = int(clip_batch_size)
        config = model.config
        self.input_size = int(config.image_size)
        self.patch_size = int(config.patch_size)
        self.feat_dim = int(config.hidden_size)
        self.num_register_tokens = int(getattr(config, "num_register_tokens", 0))
        mean = torch.as_tensor(mean, dtype=torch.float32)
        std = torch.as_tensor(std, dtype=torch.float32)
        self.register_buffer("_mean", mean.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", std.view(1, 3, 1, 1), persistent=False)
        self.model.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True):
        return super().train(False)

    def token_grid_shape(self, video: torch.Tensor) -> tuple[int, int, int]:
        spatial = self.input_size // self.patch_size
        return int(video.shape[2]), spatial, spatial

    def _preprocess(self, video: torch.Tensor) -> torch.Tensor:
        flat = resize_normalize_frames(
            video,
            input_size=self.input_size,
            mean=self._mean,
            std=self._std,
            resize_mode=self.resize_mode,
        )
        return flat.to(dtype=self.compute_dtype)

    def _extract_frames(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixels).last_hidden_state[
            :, 1 + self.num_register_tokens :, :
        ]

    def extract_tokens(self, video: torch.Tensor, requires_grad: bool) -> torch.Tensor:
        b, _, t, _, _ = video.shape
        pixels = self._preprocess(video)
        with torch.set_grad_enabled(requires_grad and torch.is_grad_enabled()):
            chunk_size = self.clip_batch_size or pixels.shape[0]
            outputs = []
            for chunk in pixels.split(chunk_size):
                outputs.append(
                    checkpoint(self._extract_frames, chunk, use_reentrant=False)
                    if chunk.requires_grad
                    else self._extract_frames(chunk)
                )
            out = torch.cat(outputs)
        spatial = self.input_size // self.patch_size
        expected = t * spatial * spatial
        if out.shape[0] != b * t or out.shape[1] != spatial * spatial:
            raise RuntimeError(
                f"DINOv3 returned {tuple(out.shape)}, expected "
                f"[B*T,{spatial * spatial},{self.feat_dim}]"
            )
        return out.reshape(b, expected, self.feat_dim)
