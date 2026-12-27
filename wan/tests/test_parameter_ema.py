"""Trainable-parameter EMA precision and exception-safe weight swaps."""

import copy

import pytest
import torch
from torch import nn

from method.objectives.parameter_ema import TrainableParameterEMA


def test_generator_ema_tracks_only_trainable_parameters_and_restores_after_error():
    net = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    net[0].requires_grad_(False)
    net.to(torch.bfloat16)
    ema = TrainableParameterEMA(net, beta=0.9)
    assert set(ema.names) == {"1.weight", "1.bias"}
    assert all(
        value.dtype == torch.float32
        for key, value in ema.named_buffers()
        if key != "updates"
    )
    initial = copy.deepcopy(net.state_dict())
    with torch.no_grad():
        net[1].weight.add_(1)
        net[1].bias.add_(1)
    online = copy.deepcopy(net.state_dict())
    ema.update(net)
    assert ema.updates.item() == 1
    for name in ema.names:
        torch.testing.assert_close(
            getattr(ema, ema._key(name)),
            initial[name].float().lerp(online[name].float(), 0.1),
        )
    with pytest.raises(RuntimeError, match="sampling error"):
        with ema.use_weights(net):
            for name in ema.names:
                torch.testing.assert_close(
                    net.state_dict()[name],
                    getattr(ema, ema._key(name)).to(torch.bfloat16),
                )
            torch.testing.assert_close(
                net[0].weight, online["0.weight"], rtol=0, atol=0
            )
            raise RuntimeError("sampling error")
    for name, value in net.state_dict().items():
        torch.testing.assert_close(value, online[name], rtol=0, atol=0)


@pytest.mark.parametrize("size", ["1p3b", "14b"])
def test_original_nextgan_release_enables_ema(size):
    from importlib import import_module

    def config(objective):
        return import_module(
            f"method.configs.experiments.{objective}.wan21_{size}_latent_dit"
        ).make_config().model.config

    assert config("nextgan").generator_ema_beta == 0.999
    assert config("logistic").generator_ema_beta is None


def test_original_nextgan_ema_lifecycle(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import torch.distributed.checkpoint as dcp
    from method.models.nextgan import GANVideoModel
    from method.models.representation_base import WanRepresentationModel
    from method.checkpointing.dcp import ModelWrapper

    def tiny_init(model, config):
        nn.Module.__init__(model)
        model.net = nn.Linear(1, 1, bias=False)
        nn.init.ones_(model.net.weight)
        model.optimizer_dict = {"net": torch.optim.SGD(model.net.parameters(), lr=1)}

    monkeypatch.setattr(WanRepresentationModel, "__init__", tiny_init)
    monkeypatch.setattr(WanRepresentationModel, "on_train_start", lambda self, _: self.net.bfloat16())
    monkeypatch.setattr(WanRepresentationModel, "forward", lambda self: self.net.weight.item())
    monkeypatch.setattr(WanRepresentationModel, "backward_simulation", lambda self, *_: self.net.weight.item())
    cfg = SimpleNamespace(generator_ema_beta=0.5)
    model = GANVideoModel(cfg)
    model.on_train_start()
    optimizer = model.optimizer_dict["net"]
    optimizer.zero_grad()
    model.net.weight.sum().backward()
    optimizer.step()
    model.on_before_zero_grad(object(), None, iteration=0)
    assert model.generator_ema.updates.item() == 0
    model.on_before_zero_grad(optimizer, None, iteration=0)
    assert model.generator_ema.updates.item() == 1
    assert model.backward_simulation(None, None, (1,), 1) == 0
    dcp.save(ModelWrapper(model).state_dict(), checkpoint_id=tmp_path)
    restored = GANVideoModel(cfg)
    restored.on_train_start()
    wrapper = ModelWrapper(restored, strict=True)
    state = wrapper.state_dict()
    dcp.load(state, checkpoint_id=tmp_path)
    wrapper.load_state_dict(state)
    assert restored.generator_ema.updates.item() == 1
    nn.Module.train(restored, False)
    assert restored() == restored.backward_simulation(None, None, (1,), 1) == 0.5
    assert restored.backward_simulation(None, None, (1,), 1, with_grad=True) == 0
    assert restored.net.weight.item() == 0
