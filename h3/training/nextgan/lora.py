"""Explicit, checkpoint-safe H3 adapters with one owner for frozen base weights.

Adapters preserve the published projection ``weight``/``bias`` names. Their
branch is an ordinary forward argument threaded through the native H3 blocks;
there is no mutable enable/disable switch or separately registered base model.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_H3_TARGET = re.compile(
    r"(?:^|\.)transformer_blocks\.\d+\."
    r"(?:attn\.(?:to_[qkv]|to_qkv|to_out\.0)|ff\.net\.(?:0\.proj|2))$"
)


class LoRALinear(nn.Linear):
    """A published Linear plus a low-rank update selected by the caller."""

    supports_adapter_mode = True

    def __init__(self, base: nn.Linear, *, rank: int = 64, alpha: float = 64.0) -> None:
        # Do not allocate another full projection before reusing the original.
        nn.Module.__init__(self)
        if type(rank) is not int or rank < 1:
            raise ValueError("LoRA rank must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("LoRA alpha must be finite and positive")
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        factory = {"device": self.weight.device, "dtype": self.weight.dtype}
        self.lora_A = nn.Parameter(torch.empty((rank, self.in_features), **factory))
        self.lora_B = nn.Parameter(torch.empty((self.out_features, rank), **factory))
        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        """Construction-time initialization; meta loading needs the callback below."""
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, input: torch.Tensor, adapter_mode: str | None = None) -> torch.Tensor:
        if adapter_mode not in {None, "base", "student"}:
            raise ValueError("adapter_mode must be None, 'base', or 'student'")
        result = F.linear(input, self.weight, self.bias)
        if adapter_mode != "student":
            return result
        update = F.linear(F.linear(input, self.lora_A), self.lora_B)
        return result + update * self.scaling


def install_lora(
    transformer: nn.Module,
    *,
    rank: int = 64,
    alpha: float = 64.0,
    target_modules: Iterable[str] | None = None,
    linear_type: type[LoRALinear] = LoRALinear,
) -> tuple[str, ...]:
    """Freeze H3 and adapt its joint-block attention/FFN before FSDP wrapping.

    Explicit targets must name supported native H3 projections; the returned
    stable list belongs in the run/checkpoint contract. Refiner and modality
    input/output projections remain frozen in this first implementation.
    """
    from torch.distributed.tensor import DTensor

    if any(isinstance(parameter, DTensor) for parameter in transformer.parameters()):
        raise ValueError("install LoRA before tensor parallel/FSDP preparation")
    if any(isinstance(module, LoRALinear) for module in transformer.modules()):
        raise ValueError("H3 already contains LoRA projections")
    modules = dict(transformer.named_modules())
    targets = (
        tuple(
            name
            for name, module in modules.items()
            if _H3_TARGET.search(name) and isinstance(module, nn.Linear)
        )
        if target_modules is None
        else tuple(target_modules)
    )
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("LoRA targets must be nonempty and unique")
    for name in targets:
        if not _H3_TARGET.search(name) or not isinstance(modules.get(name), nn.Linear):
            raise ValueError(f"unsupported H3 LoRA projection: {name!r}")
    transformer.requires_grad_(False)
    for name in targets:
        parent_name, _, child_name = name.rpartition(".")
        parent = transformer.get_submodule(parent_name) if parent_name else transformer
        setattr(parent, child_name, linear_type(modules[name], rank=rank, alpha=alpha))
    return targets


def lora_named_parameters(module: nn.Module) -> Iterator[tuple[str, nn.Parameter]]:
    """Yield adapters only, suitable for the G optimizer and adapter-only EMA."""
    for name, child in module.named_modules():
        if isinstance(child, LoRALinear):
            prefix = f"{name}." if name else ""
            yield prefix + "lora_A", child.lora_A
            yield prefix + "lora_B", child.lora_B


def lora_parameter_names(module: nn.Module) -> tuple[str, ...]:
    return tuple(name for name, _parameter in lora_named_parameters(module))


def _initial_adapter_tensor(name: str, target: torch.Tensor, seed: int) -> torch.Tensor:
    digest = hashlib.sha256(f"{int(seed)}:{name}".encode()).digest()
    generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big"))
    value = torch.empty(tuple(target.shape), device="cpu", dtype=torch.float32)
    if name.endswith(".lora_B") or name == "lora_B":
        value.zero_()
    else:
        value.uniform_(
            -1.0 / math.sqrt(value.shape[1]), 1.0 / math.sqrt(value.shape[1]), generator=generator
        )
    return value.to(dtype=target.dtype)


def make_lora_missing_key_resolver(module: nn.Module, *, seed: int = 0):
    """Return a strict-loader callback resolving only this module's adapter keys.

    Keys are relative to the ``PretrainedWeightSource.model_path`` module passed
    here. The loader calls this only for absent keys, preserving trained adapter
    values on a compatible warm start. No base key is synthesized.
    """
    expected = {name: tuple(parameter.shape) for name, parameter in lora_named_parameters(module)}

    def resolve(
        key: str, target: torch.Tensor, _available: Mapping[str, Any]
    ) -> torch.Tensor | None:
        if key not in expected:
            return None
        if tuple(target.shape) != expected[key]:
            raise ValueError(f"LoRA initialization shape changed for {key!r}")
        return _initial_adapter_tensor(key, target, seed)

    return resolve


@torch.no_grad()
def initialize_lora_parameters_(
    module: nn.Module, *, seed: int = 0, missing_keys: Iterable[str] | None = None
) -> tuple[str, ...]:
    """Initialize exact new adapters after materialization, preserving all base keys.

    Pass the loader's missing-key set when used after a compatible load. On a
    strict DCP resume this initializer must not run: the checkpoint restores the
    existing adapters instead. Full tensors are small adapter tensors only.
    """
    parameters = dict(lora_named_parameters(module))
    selected = set(parameters) if missing_keys is None else set(missing_keys) & set(parameters)
    if any(parameters[name].is_meta for name in selected):
        raise ValueError("LoRA must be materialized before initialization")
    values = {
        name: _initial_adapter_tensor(name, parameters[name], seed) for name in sorted(selected)
    }
    if not values:
        return ()
    from torch.distributed.tensor import DTensor

    if any(isinstance(parameters[name], DTensor) for name in selected):
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

        set_model_state_dict(
            module,
            model_state_dict=values,
            options=StateDictOptions(
                full_state_dict=True, broadcast_from_rank0=False, strict=False
            ),
        )
    else:
        for name, value in values.items():
            parameters[name].copy_(value.to(device=parameters[name].device))
    return tuple(values)


__all__ = [
    "LoRALinear",
    "install_lora",
    "lora_named_parameters",
    "lora_parameter_names",
    "make_lora_missing_key_resolver",
    "initialize_lora_parameters_",
]
