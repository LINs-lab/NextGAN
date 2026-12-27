"""The shared Wan lifecycle must preserve construction and CP semantics."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from method.models import representation_base, wan_base
from method.models.rcm import T2VDistillModel_rCM
from method.models.rcm_causal import T2VCausalModel
from method.models.representation_base import WanRepresentationModel
from method.models.wan_base import WanBase


class TinyWan(nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events
        self.projection = nn.Linear(4, 3)

    def fully_shard(self, *, mesh, mp_policy):
        assert mesh is not None
        assert mp_policy.reduce_dtype == torch.float32
        self.events.append("shard_children")

    def to_empty(self, *, device):
        assert device == "cuda"
        self.events.append("materialize")
        return super().to_empty(device="cpu")

    def init_weights(self):
        self.events.append("initialize")
        self.projection.reset_parameters()


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("hooks", [False, True])
def test_shared_builder_preserves_weights_rng_and_setup_order(monkeypatch, sharded, hooks):
    def build(use_shared):
        torch.manual_seed(83)
        events = []
        model = WanBase(SimpleNamespace(precision="float32"))
        model.fsdp_device_mesh = object() if sharded else None

        def instantiate(_):
            events.append("instantiate")
            return TinyWan(events)

        def before_shard(net):
            assert net.projection.weight.device.type == "meta"
            events.append("before_shard")
            net.register_parameter("extra", nn.Parameter(torch.empty(3)))

        def after_init(net):
            assert net.projection.weight.device.type == "cpu"
            events.append("after_init")
            nn.init.normal_(net.extra)

        def shard_root(net, *, mesh, mp_policy, reshard_after_forward):
            assert mesh is model.fsdp_device_mesh
            assert mp_policy.reduce_dtype == torch.float32
            assert reshard_after_forward
            events.append("shard_root")
            return net

        def broadcast(net, mesh):
            assert mesh is model.fsdp_device_mesh
            assert all(p.device.type == "cpu" for p in net.parameters())
            events.append("broadcast")

        @contextmanager
        def materialization_context():
            events.append("context_enter")
            yield
            events.append("context_exit")

        with monkeypatch.context() as patch:
            patch.setattr(wan_base, "lazy_instantiate", instantiate)
            patch.setattr(wan_base, "fully_shard", shard_root)
            patch.setattr(wan_base, "broadcast_dtensor_model_states", broadcast)
            if use_shared:
                net = model.build_wan_network(
                    None,
                    before_shard=before_shard if hooks else None,
                    after_init=after_init if hooks else None,
                    materialization_context=materialization_context,
                )
            else:
                # Frozen pre-extraction order, including initialization before
                # state broadcast. CPU materialization substitutes only CUDA.
                with torch.device("meta"):
                    net = instantiate(None)
                    if hooks:
                        before_shard(net)
                if sharded:
                    policy = wan_base.MixedPrecisionPolicy(reduce_dtype=torch.float32)
                    net.fully_shard(mesh=model.fsdp_device_mesh, mp_policy=policy)
                    net = shard_root(
                        net, mesh=model.fsdp_device_mesh, mp_policy=policy,
                        reshard_after_forward=True,
                    )
                with materialization_context():
                    net.to_empty(device="cuda")
                    net.init_weights()
                    if hooks:
                        after_init(net)
                if sharded:
                    broadcast(net, model.fsdp_device_mesh)
        return net.state_dict(), torch.get_rng_state(), events

    expected, expected_rng, expected_events = build(False)
    actual, actual_rng, actual_events = build(True)
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert torch.equal(actual_rng, expected_rng)
    assert actual_events == expected_events


@pytest.mark.parametrize("model_class", [
    WanRepresentationModel, T2VDistillModel_rCM, T2VCausalModel,
])
def test_method_wrappers_delegate_to_the_same_builder(monkeypatch, model_class):
    model = model_class.__new__(model_class)
    nn.Module.__init__(model)
    model.fsdp_device_mesh = None
    model.config = SimpleNamespace(lora=SimpleNamespace(enabled=True))
    marker = object()
    result = nn.Linear(2, 2)
    events = []

    def shared_builder(self, config, **kwargs):
        assert self is model and config is marker
        events.append("shared_builder")
        if "before_shard" in kwargs:
            kwargs["before_shard"](result)
            kwargs["after_init"](result)
        else:
            with kwargs["materialization_context"]():
                pass
        return result

    monkeypatch.setattr(WanBase, "build_wan_network", shared_builder)
    monkeypatch.setattr(representation_base, "inject_lora", lambda net, config: events.append("inject_lora") or ["projection"])
    monkeypatch.setattr(representation_base, "initialize_lora_weights", lambda net: events.append("initialize_lora"))
    # Native timers may assume CUDA; the timer context is not under test.
    from method.models import rcm, rcm_causal
    monkeypatch.setattr(rcm.misc, "timer", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(rcm_causal.misc, "timer", lambda *_args, **_kwargs: nullcontext())
    build = model._build_net if model_class is WanRepresentationModel else model.build_net
    assert build(marker) is result
    assert events == (["shared_builder", "inject_lora", "initialize_lora"]
                      if model_class is WanRepresentationModel else ["shared_builder"])


@pytest.mark.parametrize("contract", [None, "wan.inputs"])
def test_sync_keeps_condition_and_tensor_contract_semantics(monkeypatch, contract):
    model = WanBase(SimpleNamespace(precision="float32"))
    group = SimpleNamespace(size=lambda: 2)
    monkeypatch.setattr(model, "get_context_parallel_group", lambda: group)
    tensor = torch.ones(2)
    calls = []
    condition = SimpleNamespace(broadcast=lambda actual_group: calls.append(actual_group) or "condition")

    def broadcast(value, actual_group, **kwargs):
        assert value is tensor and actual_group is group
        assert kwargs == {
            "assume_same_tensor_metadata": contract is not None,
            "tensor_contract": None if contract is None else "wan.inputs.0",
        }
        return value + 1

    monkeypatch.setattr(wan_base, "broadcast", broadcast)
    actual_tensor, actual_condition = model.sync(tensor, condition, tensor_contract=contract)
    torch.testing.assert_close(actual_tensor, torch.full((2,), 2.0))
    assert actual_condition == "condition" and calls == [group]


def test_sync_without_context_parallel_keeps_identity(monkeypatch):
    model = WanBase(SimpleNamespace(precision="bfloat16"))
    monkeypatch.setattr(model, "get_context_parallel_group", lambda: None)
    tensor = torch.ones(2)
    assert model.sync(tensor) is tensor
    assert model.precision == torch.bfloat16
    assert model.tensor_kwargs == {"device": "cuda", "dtype": torch.bfloat16}
