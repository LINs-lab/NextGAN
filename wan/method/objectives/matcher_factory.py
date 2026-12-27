"""Configuration and construction helpers for TBSM matchers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from method.objectives.representation_factory import build_representation_modules
from method.objectives.tbsm import RepresentationScattering


def build_matchers(
    configs: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> nn.ModuleList:
    """Construct the configured scattering modules."""
    return build_representation_modules(
        configs,
        device,
        lambda representor, config: RepresentationScattering(
            representor,
            tracker=config["tracker"],
            **config["params"],
        ),
    )
