"""Frozen InternVideo-Next representor for TBSM scattering."""

from __future__ import annotations

import sys
import warnings
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import nn

from method.representations.clip import FrozenClipRepresentor, ResizeMode


@contextmanager
def _default_dtype(dtype: torch.dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@contextmanager
def _optional_flash_attn_imports():
    """Let the official module import when its fused path is disabled."""
    try:
        import flash_attn  # noqa: F401

        yield
        return
    except ImportError:
        pass

    class _UnavailableKernel(nn.Module):
        def __init__(self, *args, **kwargs):
            del args, kwargs
            raise RuntimeError("FlashAttention kernel was instantiated unexpectedly")

    def _unavailable(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("FlashAttention kernel was called unexpectedly")

    modules: dict[str, ModuleType] = {}
    for name in (
        "flash_attn",
        "flash_attn.flash_attn_interface",
        "flash_attn.bert_padding",
        "flash_attn.modules",
        "flash_attn.modules.mlp",
        "flash_attn.ops",
        "flash_attn.ops.rms_norm",
    ):
        module = ModuleType(name)
        module.__spec__ = ModuleSpec(name, loader=None)
        modules[name] = module
    modules["flash_attn.flash_attn_interface"].flash_attn_varlen_qkvpacked_func = (
        _unavailable
    )
    modules["flash_attn.bert_padding"].unpad_input = _unavailable
    modules["flash_attn.bert_padding"].pad_input = _unavailable
    modules["flash_attn.modules.mlp"].FusedMLP = _UnavailableKernel
    modules["flash_attn.ops.rms_norm"].DropoutAddRMSNorm = _UnavailableKernel
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, prior in previous.items():
            if prior is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prior


class InternVideoNextRepresentor(FrozenClipRepresentor):
    """Encode videos into frozen InternVideo-Next patch tokens ``[B,N,D]``."""

    # Upstream variable-length position interpolation hardcodes CUDA placement.
    pad_clips_to_num_frames = True

    def __init__(
        self,
        model_path: str | Path | None = None,
        resize_mode: ResizeMode = "stretch",
        clip_batch_size: int = 0,
        use_fused_kernels: bool = True,
        *,
        model: nn.Module | None = None,
        processor: Any | None = None,
    ) -> None:
        if model is None:
            if model_path is None:
                raise ValueError("model_path is required when model is not provided")
            from safetensors.torch import load_file
            from transformers import AutoConfig, AutoModel, VideoMAEImageProcessor

            model_path = Path(model_path)
            sdpa_flash = False
            if use_fused_kernels and torch.cuda.is_available():
                capability = torch.cuda.get_device_capability()
                sdpa_flash = (
                    capability[0] >= 8
                    and hasattr(torch.nn.functional, "scaled_dot_product_attention")
                    and torch.backends.cuda.flash_sdp_enabled()
                )
            if use_fused_kernels and not sdpa_flash:
                warnings.warn(
                    "InternVideo-Next fused SDPA is unavailable; using the exact "
                    "unfused attention path",
                    RuntimeWarning,
                    stacklevel=2,
                )
            with _optional_flash_attn_imports():
                config = AutoConfig.from_pretrained(
                    str(model_path), trust_remote_code=True, local_files_only=True
                )
                config.model_config.update(
                    # The vendored InternVideo implementation routes this flag
                    # through torch.scaled_dot_product_attention, which selects
                    # the H800 FlashAttention kernel without a flash-attn wheel.
                    use_flash_attn=sdpa_flash,
                    use_fused_rmsnorm=False,
                    use_fused_mlp=False,
                )
                with _default_dtype(torch.float16):
                    model = AutoModel.from_config(
                        config,
                        trust_remote_code=True,
                    )
            state = load_file(str(model_path / "model.safetensors"), device="cpu")
            model.load_state_dict(state, strict=True, assign=True)
            processor = VideoMAEImageProcessor.from_pretrained(
                str(model_path), local_files_only=True
            )
        if processor is None:
            raise ValueError("processor is required when model is provided")
        config = model.config.model_config
        super().__init__(
            model=model,
            processor=processor,
            num_frames=config["num_frames"],
            input_size=config["img_size"],
            patch_size=config["patch_size"],
            tubelet_size=config["tubelet_size"],
            feat_dim=config["embed_dim"],
            resize_mode=resize_mode,
            clip_batch_size=clip_batch_size,
        )

    def _extract_clip(self, pixels: torch.Tensor) -> torch.Tensor:
        # Shared video preprocessing runs in FP32. Checkpoint assignment or a
        # later model.to(dtype=...) can leave this frozen backbone in FP16/BF16.
        # Align the input without moving devices or severing its gradient path.
        reference = next(
            (parameter for parameter in self.model.parameters() if parameter.is_floating_point()),
            None,
        )
        if reference is None:
            reference = next(
                (buffer for buffer in self.model.buffers() if buffer.is_floating_point()),
                None,
            )
        if reference is not None:
            pixels = pixels.to(dtype=reference.dtype)
        return self.model.extract_features(pixel_values=pixels)
