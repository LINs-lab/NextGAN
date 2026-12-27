"""Replicated FP32 direct vector field with stateless token normalization."""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

from ..nextgan.tracker import JointPotential, freeze_parameters


@contextmanager
def fixed_tracker(tracker):
    modes = [(module, module.training) for module in tracker.modules()]
    try:
        tracker.eval()
        with freeze_parameters(tracker):
            yield tracker
    finally:
        for module, training in modes:
            module.training = training


class JointVectorTracker(JointPotential):
    """Reuse joint token attention, replacing the scalar head with a C-vector.

    Alpha is never an input. All feature coordinates use the configured midpoint H3
    representation time; the tracker has no variable time conditioning.
    """

    def __init__(self, *args, compute_dtype="fp32", **kwargs):
        if compute_dtype != "fp32":
            raise ValueError("nextGAN2 tracker requires compute_dtype=fp32")
        self.compute_dtype = compute_dtype
        kwargs.setdefault("input_activation", True)
        kwargs.setdefault("output_norm", False)
        kwargs.setdefault("attention_backend", "efficient_sdpa")
        super().__init__(*args, **kwargs)
        del self.energy_head
        self.field_head = nn.Linear(
            self.input_projection[0].out_features, self.feature_dim, bias=False
        )
        nn.init.zeros_(self.field_head.weight)  # no SN on the zero output head
        # Execution-only layout: no module, parameter, buffer or checkpoint key.
        # The caller must bind the active Native state on each new worker.
        self._usp_parallel_state = None

    def forward(self, tokens, metadata, condition=None):
        with torch.autocast(
            device_type=tokens.device.type, enabled=False, cache_enabled=False
        ):
            hidden, meta = self._encode_tokens(tokens, metadata, condition)
            field = self.field_head(hidden)
            return torch.where(meta.valid_mask.unsqueeze(-1), field, 0.0)

    @torch.no_grad()
    def _zero_output_head(self):
        # The shared trunk constructor initializes before field_head exists.
        head = self.field_head if hasattr(self, "field_head") else self.energy_head
        nn.init.zeros_(head.weight)

    def normalize_pair(self, real, fake, metadata, *, detach_fake):
        real = real.detach().float()
        fake = fake.float() if not detach_fake else fake.detach().float()
        valid = metadata.expanded(real).valid_mask.unsqueeze(-1)
        def normalize(value):
            value = torch.where(valid, value, 0.0)
            value = F.normalize(value, dim=-1) * math.sqrt(self.feature_dim)
            return torch.where(valid, value, 0.0)

        return normalize(real), normalize(fake)
