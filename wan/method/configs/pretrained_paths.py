"""Canonical local paths for Wan base assets and cached video datasets."""

from __future__ import annotations

from pathlib import Path
import os

SOURCE_ROOT = Path(__file__).resolve().parents[2]
VIDEO_DATA_ROOT = Path(os.environ.get("RCM_DATA_ROOT", SOURCE_ROOT / "data"))
PRETRAINED_ROOT = VIDEO_DATA_ROOT / "pretrained"


def video_asset_path(relative: str) -> str:
    """Resolve a relative asset path under the configured local data root."""
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a relative video asset path: {relative}")
    return str(VIDEO_DATA_ROOT / path)

# Converted official Wan weights used to initialize the trainable backbone.
WAN_BASE_ROOT = PRETRAINED_ROOT / "wan_base"
WAN_NATIVE_ROOT = WAN_BASE_ROOT / "native"
WAN_DIFFUSERS_ROOT = WAN_BASE_ROOT / "diffusers"
WAN_1P3B_BASE_DCP = WAN_NATIVE_ROOT / "Wan2.1-T2V-1.3B.dcp"
WAN_14B_BASE_DCP = WAN_NATIVE_ROOT / "Wan2.1-T2V-14B.dcp"
WAN_VAE_PTH = WAN_NATIVE_ROOT / "Wan2.1_VAE.pth"
WAN_NEGATIVE_EMBEDDING = WAN_NATIVE_ROOT / "umT5_wan_negative_emb.pt"
WAN_1P3B_DIFFUSERS = WAN_DIFFUSERS_ROOT / "Wan2.1-T2V-1.3B-Diffusers"

WAN_250K_DATASET_ROOT = video_asset_path(
    "datasets/Wan_datasets/Wan2.1_14B_480p_16:9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K"
)
