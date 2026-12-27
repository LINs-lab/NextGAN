"""FP32 EMA of trainable Wan parameters, retaining FSDP2 shard placements."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def canonical_parameter_name(name):
    return ".".join(part for part in name.split(".") if part != "_checkpoint_wrapped_module")


def named_parameters_for_ema(module):
    parameters = {}
    for name, parameter in module.named_parameters():
        name = canonical_parameter_name(name)
        if name in parameters:
            raise ValueError("Duplicate canonical EMA parameter name: " + name)
        parameters[name] = parameter
    return parameters


class TrainableParameterEMA(nn.Module):
    """Frozen base weights are constant; only LoRA/trainable weights need copies."""

    def __init__(self, net, beta=0.999):
        super().__init__()
        if not 0 <= beta < 1:
            raise ValueError("generator_ema_beta must be in [0, 1)")
        self.beta = float(beta)
        module = net.module if isinstance(net, DDP) else net
        parameters = named_parameters_for_ema(module)
        self.names = tuple(name for name, p in parameters.items() if p.requires_grad)
        if not self.names:
            raise ValueError("generator EMA requires trainable parameters")
        for name, parameter in parameters.items():
            if name in self.names:
                self.register_buffer(self._key(name), parameter.detach().float().clone())
        self.register_buffer("updates", torch.zeros((), dtype=torch.int64))

    @staticmethod
    def _key(name):
        # Names encode FQNs so strict DCP loading also checks parameter identity.
        return "shadow_" + hashlib.sha256(name.encode()).hexdigest()

    def _bindings(self, net):
        module = net.module if isinstance(net, DDP) else net
        parameters = named_parameters_for_ema(module)
        return tuple((parameters[name], getattr(self, self._key(name))) for name in self.names)

    @torch.no_grad()
    def reset(self, net):
        for parameter, shadow in self._bindings(net):
            shadow.copy_(parameter.detach().float())
        self.updates.zero_()

    @torch.no_grad()
    def update(self, net):
        for parameter, shadow in self._bindings(net):
            shadow.lerp_(parameter.detach().float(), 1 - self.beta)
        self.updates.add_(1)

    @contextmanager
    def use_weights(self, net):
        # DTensor clone/copy and FSDP unsharding need version counters even
        # when the sampler runs under torch.inference_mode(). Preserve its
        # no-grad behavior and restore both caller modes on exit.
        grad_enabled = torch.is_grad_enabled()
        with torch.inference_mode(False), torch.set_grad_enabled(grad_enabled):
            bindings = self._bindings(net)
            saved = [parameter.detach().clone() for parameter, _ in bindings]
            try:
                with torch.no_grad():
                    for parameter, shadow in bindings:
                        parameter.copy_(shadow.to(dtype=parameter.dtype))
                device_type = bindings[0][0].device.type
                with torch.autocast(
                    device_type=device_type,
                    enabled=torch.is_autocast_enabled(device_type),
                    dtype=torch.get_autocast_dtype(device_type), cache_enabled=False,
                ):
                    yield
            finally:
                with torch.no_grad():
                    for (parameter, _), original in zip(bindings, saved):
                        parameter.copy_(original)
