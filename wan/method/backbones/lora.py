"""Small FSDP2-friendly LoRA implementation for the RCM Wan backbone."""

from __future__ import annotations

import fnmatch
import math
from contextlib import contextmanager
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_WAN_TARGETS = (
    "blocks.*.self_attn.q",
    "blocks.*.self_attn.k",
    "blocks.*.self_attn.v",
    "blocks.*.self_attn.o",
    "blocks.*.cross_attn.q",
    "blocks.*.cross_attn.k",
    "blocks.*.cross_attn.v",
    "blocks.*.cross_attn.o",
    "blocks.*.ffn.0",
    "blocks.*.ffn.2",
)


@dataclass
class LoRAConfig:
    enabled: bool = False
    rank: int = 16
    alpha: float | None = None
    dropout: float = 0.0
    targets: tuple[str, ...] = field(default_factory=lambda: DEFAULT_WAN_TARGETS)

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {self.rank}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {self.dropout}")
        if not self.targets:
            raise ValueError("LoRA targets cannot be empty")

    @property
    def scale(self) -> float:
        return float(self.alpha if self.alpha is not None else self.rank) / self.rank


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank residual."""

    def __init__(self, base: nn.Linear, config: LoRAConfig) -> None:
        super().__init__()
        self.base = base
        self.rank = config.rank
        alpha = config.alpha if config.alpha is not None else config.rank
        self.scale = float(alpha) / config.rank
        self.dropout = nn.Dropout(config.dropout) if config.dropout else nn.Identity()
        # Runtime switch used by the shared-base latent DiT teacher.  The
        # base weight remains the same module in both student and teacher
        # paths; only this residual is toggled off for the teacher pass.
        self.lora_enabled = True
        self.lora_A = nn.Parameter(
            torch.empty(
                config.rank,
                base.in_features,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        self.lora_B = nn.Parameter(
            torch.empty(
                base.out_features,
                config.rank,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        self.base.requires_grad_(False)
        if not self.lora_A.is_meta:
            self.reset_lora_parameters()

    @property
    def weight(self) -> nn.Parameter:
        """Expose the frozen base weight for ``nn.Linear``-compatible init code."""
        return self.base.weight

    @property
    def bias(self) -> nn.Parameter | None:
        """Expose the frozen base bias for ``nn.Linear``-compatible init code."""
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.lora_enabled:
            return self.base(inputs)
        residual = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
        return self.base(inputs) + residual * self.scale


@contextmanager
def lora_disabled(model: nn.Module):
    """Temporarily disable all LoRA residuals in ``model``.

    The context only mutates a small boolean on each :class:`LoRALinear`;
    parameters are neither copied nor re-registered.  This lets a frozen
    teacher reuse the student's base Wan weights while preserving gradients
    with respect to the teacher input.
    """
    modules = tuple(module for module in model.modules() if isinstance(module, LoRALinear))
    states = tuple(module.lora_enabled for module in modules)
    for module in modules:
        module.lora_enabled = False
    try:
        yield
    finally:
        for module, state in zip(modules, states):
            module.lora_enabled = state


def _replace_submodule(root: nn.Module, name: str, replacement: nn.Module) -> None:
    parent_name, _, child_name = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, child_name, replacement)


def inject_lora(model: nn.Module, config: LoRAConfig) -> tuple[str, ...]:
    """Freeze ``model`` and replace configured linear layers before FSDP wraps it."""
    if not config.enabled:
        return ()
    model.requires_grad_(False)
    matches: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(
            fnmatch.fnmatchcase(name, pattern) for pattern in config.targets
        ):
            matches.append((name, module))
    if not matches:
        raise ValueError(f"No nn.Linear modules matched LoRA targets: {config.targets}")
    for name, module in matches:
        _replace_submodule(model, name, LoRALinear(module, config))
    return tuple(name for name, _ in matches)


def initialize_lora_weights(model: nn.Module) -> None:
    """Initialize adapters after a meta model has been materialized by ``to_empty``."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.reset_lora_parameters()


def iter_lora_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            yield module.lora_A
            yield module.lora_B


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach()
        for name, value in model.state_dict().items()
        if name.endswith(("lora_A", "lora_B"))
    }


@torch.no_grad()
def merge_lora(model: nn.Module) -> tuple[str, ...]:
    """Merge local LoRA layers into their base weights for inference/export."""
    matches = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    ]
    for name, module in matches:
        module.base.weight.add_(module.lora_B @ module.lora_A, alpha=module.scale)
        _replace_submodule(model, name, module.base)
    return tuple(name for name, _ in matches)
