"""Strict model/Adam/EMA restoration across checkpoint wrappers."""

import copy

import torch
from torch import nn
import torch.distributed.checkpoint as dcp
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)

from method.objectives.parameter_ema import TrainableParameterEMA
from method.checkpointing.dcp import ModelWrapper, OptimizerWrapper


class Learner(nn.Module):
    def __init__(self, wrapped=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 4))
        if wrapped:
            self.net[0] = checkpoint_wrapper(self.net[0])
            self.net[2] = checkpoint_wrapper(self.net[2])
        self.generator_ema = TrainableParameterEMA(self.net)


def step(model, optimizer, x):
    model.net(x).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.generator_ema.update(model.net)


def test_strict_native_model_adam_ema_restore_and_next_update_with_new_checkpoint_wrappers(
    tmp_path,
):
    torch.manual_seed(42)
    source = Learner()
    optimizer = torch.optim.AdamW(source.net.parameters(), lr=1e-3)
    x = torch.randn(3, 4)
    for _ in range(3):
        step(source, optimizer, x)
    dcp.save(
        {
            "model": ModelWrapper(source, strict=True),
            "optimizer": OptimizerWrapper(source, optimizer),
        },
        checkpoint_id=str(tmp_path),
    )
    target = Learner(wrapped=True)
    target_optimizer = torch.optim.AdamW(target.net.parameters(), lr=1e-3)
    assert target.generator_ema.names == source.generator_ema.names
    assert list(target.generator_ema.state_dict()) == list(
        source.generator_ema.state_dict()
    )
    dcp.load(
        {
            "model": ModelWrapper(target, strict=True),
            "optimizer": OptimizerWrapper(target, target_optimizer),
        },
        checkpoint_id=str(tmp_path),
    )
    for a, b in zip(source.parameters(), target.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(optimizer.state.values(), target_optimizer.state.values()):
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    step(source, optimizer, x)
    step(target, target_optimizer, x)
    for a, b in zip(source.parameters(), target.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for key, value in source.generator_ema.state_dict().items():
        torch.testing.assert_close(
            value, target.generator_ema.state_dict()[key], rtol=0, atol=0
        )
    before = copy.deepcopy(target.state_dict())
    with target.generator_ema.use_weights(target.net):
        assert torch.isfinite(target.net(x)).all()
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
