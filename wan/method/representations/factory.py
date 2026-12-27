"""Construction helpers for configured frozen video representors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from method.representations.internvideo_next.representor import (
    InternVideoNextRepresentor,
)
from method.representations.latent_dit import LatentDiTRepresentor
from method.representations.dinov3.representor import DINOv3Representor
from method.representations.videomae.representor import VideoMAERepresentor
from method.representations.vjepa2.representor import VJEPA2Representor


REPRESENTOR_TYPES: Mapping[str, type[nn.Module]] = {
    "internvideo_next": InternVideoNextRepresentor,
    "videomae": VideoMAERepresentor,
    "videomae_v2": VideoMAERepresentor,
    "vjepa2": VJEPA2Representor,
    "dinov3": DINOv3Representor,
    "latent_dit": LatentDiTRepresentor,
}


def build_representor(config: Mapping[str, Any], device: torch.device) -> nn.Module:
    """Instantiate one configured representor and move it to ``device``."""
    kwargs = dict(config)
    if "type" not in kwargs:
        raise ValueError("Representor config requires an explicit 'type'")
    representor_type = str(kwargs.pop("type")).lower()
    representor_cls = REPRESENTOR_TYPES.get(representor_type)
    if representor_cls is None:
        supported = ", ".join(sorted(REPRESENTOR_TYPES))
        raise ValueError(
            f"Unknown representor type={representor_type!r}; supported: {supported}"
        )
    return representor_cls(**kwargs).to(device)
