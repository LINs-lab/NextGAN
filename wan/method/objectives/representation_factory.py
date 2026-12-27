"""Shared construction loop for representation-space modules."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import inspect
from typing import Any, TypeVar

import torch
from torch import nn

from method.representations.factory import build_representor
from method.objectives.tracker import TextConditionedTracker

ModuleT = TypeVar("ModuleT", bound=nn.Module)


class TrackedRepresentation(nn.Module):
    """A representation and vector tracker without a method-specific loss."""

    def __init__(self, representor, *, tracker, loss_weight=1.0):
        super().__init__()
        self.representor = representor
        self.tracker_cfg = dict(tracker)
        # Feature and text widths are supplied by init_tracker. Validate only
        # the current constructor schema here, before allocating a tracker.
        inspect.signature(TextConditionedTracker).bind(
            text_dim=1, feat_dim=1, **self.tracker_cfg
        )
        self.loss_weight = float(loss_weight)
        self.tracker: TextConditionedTracker

    def init_tracker(self, text_dim: int) -> None:
        """Create the tracker on the representation's parameter device."""
        dim = int(self.representor.feat_dim)
        tracker = TextConditionedTracker(
            text_dim=int(text_dim), feat_dim=dim, **self.tracker_cfg
        )
        device = next(self.representor.parameters(), torch.empty(0)).device
        self.tracker = tracker.to(device)


def build_representation_modules(
    configs: Sequence[Mapping[str, Any]],
    device: torch.device,
    builder: Callable[[nn.Module, Mapping[str, Any]], ModuleT],
) -> nn.ModuleList:
    """Build configured frozen-representor wrappers on ``device``."""
    modules = []
    for config in configs:
        representor = build_representor(config["representor"], device)
        modules.append(builder(representor, config).to(device))
    return nn.ModuleList(modules)
