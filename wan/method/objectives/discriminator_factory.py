"""Construction helpers for video representation discriminators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from method.objectives.gan import VideoRepresentationDiscriminator
from method.objectives.representation_factory import build_representation_modules


def build_discriminators(
    configs: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    loss_mode: str,
) -> nn.ModuleList:
    if loss_mode not in {"logistic", "nextgan"}:
        raise ValueError(
            f"Unsupported GAN/NextGAN loss_mode={loss_mode!r}; "
            "supported: logistic, nextgan"
        )
    force_math_attention = loss_mode == "nextgan"
    return build_representation_modules(
        configs,
        device,
        lambda representor, config: VideoRepresentationDiscriminator(
            representor,
            tracker={
                **config["tracker"],
                "energy_reduction": "sum" if loss_mode == "nextgan" else "mean",
            },
            force_math_attention=force_math_attention,
            **config.get("params", {}),
        ),
    )
