"""Text-conditioned representation-space discriminators for video GAN training."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from method.objectives.tracker import TextConditionedEnergyTracker


class VideoRepresentationDiscriminator(nn.Module):
    """A frozen video representor followed by a trainable scalar energy tracker."""

    def __init__(
        self,
        representor: nn.Module,
        *,
        tracker: dict[str, Any],
        loss_weight: float = 1.0,
        force_math_attention: bool = False,
    ) -> None:
        super().__init__()
        self.representor = representor.requires_grad_(False).eval()
        self.tracker_cfg = dict(tracker)
        self.force_math_attention = bool(force_math_attention)
        self.loss_weight = float(loss_weight)
        self.tracker: TextConditionedEnergyTracker

    def init_tracker(self, text_dim: int) -> None:
        tracker = TextConditionedEnergyTracker(
            text_dim=int(text_dim),
            feat_dim=int(self.representor.feat_dim),
            force_math_attention=self.force_math_attention,
            **self.tracker_cfg,
        )
        # Most video representors expose parameters, while the latent-DiT
        # adapter intentionally owns no weights and carries only a tiny device
        # anchor buffer for the shared Wan model. Support both forms when
        # placing the trainable tracker.
        device_tensor = next(self.representor.parameters(), None)
        if device_tensor is None:
            device_tensor = next(self.representor.buffers(), None)
        if device_tensor is None:
            # Preserve CPU/test compatibility for stateless representers.  In
            # normal training latent-DiT has its device anchor buffer, while
            # legacy parameterized representers expose a parameter; this
            # fallback is only for representers with neither.
            device_tensor = torch.empty(0)
        device = device_tensor.device
        self.tracker = tracker.to(device)

    def normalize(self, tokens: torch.Tensor) -> torch.Tensor:
        # VideoMAE can produce near-zero BF16 token rows during the first
        # decoder-backed step.  The default 1e-12 epsilon is below BF16's
        # useful range and its backward can yield NaNs for zero rows.  Do the
        # norm in FP32 with a representable epsilon, then restore the input
        # dtype for the tracker.
        normalized = F.normalize(tokens.float(), dim=-1, eps=1.0e-6)
        return normalized.to(dtype=tokens.dtype) * math.sqrt(tokens.shape[-1])

    def energy(
        self,
        tokens: torch.Tensor,
        text_emb: torch.Tensor,
        t: torch.Tensor,
        text_mask: torch.Tensor | None,
        *,
        token_grid_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        return self.tracker(
            text_emb,
            tokens,
            t,
            text_mask,
            token_grid_shape=token_grid_shape,
        )
