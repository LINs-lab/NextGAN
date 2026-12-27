import copy
import importlib.util
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from method.objectives.tbsm import RepresentationScattering
from method.representations.latent_dit import LatentDiTRepresentor
from method.backbones.lora import LoRAConfig, LoRALinear
from method.models.tbsm import TBSMVideoModel


class TinyLatentRepresentor(nn.Module):
    input_domain = "latent"
    feature_input_signature = ("noisy", (500., 500.), 1.)
    feat_dim = 4

    def __init__(self, layer):
        super().__init__()
        self.layers = (layer,)
        self.calls = []

    def sample_noise_timesteps(self, net, latent):
        return latent.new_full((latent.shape[0], 1), 500., dtype=torch.float32)

    def token_grid_shape(self, latent):
        return tuple(latent.shape[2:])

    def extract_latent_tokens_for_layers(
        self, net, latent, text, *, layers, requires_grad,
        gather_context_parallel, projected_context=None, timestep=None, feature_noise=None,
    ):
        self.calls.append((layers, requires_grad, gather_context_parallel))
        with torch.set_grad_enabled(requires_grad):
            if feature_noise is not None:
                sigma = timestep.reshape(-1, 1, 1, 1, 1) / 1000
                latent = (1-sigma)*latent + sigma*feature_noise
            tokens = latent.flatten(2).transpose(1, 2)
            return {layer: tokens * (layer + 1) for layer in layers}


def make_model():
    model = TBSMVideoModel.__new__(TBSMVideoModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(latent_feature_spatial_pool=(2, 2))
    model.net = nn.Identity()
    model.matchers = nn.ModuleList([
        RepresentationScattering(TinyLatentRepresentor(layer), 0.0, 1.0, {
            "hidden_dim": 12, "depth": 1, "num_heads": 2,
            "compute_dtype": "fp32",
        }) for layer in (7, 11, 15)
    ])
    for matcher in model.matchers:
        matcher.init_tracker(text_dim=4)
        # Simulate a trained vector head; its production initialization is zero.
        nn.init.normal_(matcher.tracker.out_proj.weight, std=0.02)
    return model


def test_three_layer_pooling_shares_extraction_and_preserves_input_gradient():
    model = make_model()
    latent = torch.randn(1, 4, 2, 4, 4, requires_grad=True)
    values = model._represent_conditioned(latent, torch.zeros(1, 2, 4), requires_grad=True)
    assert [tuple(v.shape) for v in values] == [(1, 8, 4)] * 3
    assert model._representation_grids(latent) == ((2, 2, 2),) * 3
    assert model.matchers[0].representor.calls == [((7, 11, 15), True, True)]
    assert model.matchers[1].representor.calls == []
    sum(v.square().mean() for v in values).backward()
    assert torch.isfinite(latent.grad).all() and latent.grad.abs().sum() > 0


def test_native_tbsm_step_no_reference_rollout_and_both_gradients():
    torch.manual_seed(1)
    model = make_model()
    clean = torch.randn(1, 4, 2, 4, 4)
    fake = torch.randn_like(clean, requires_grad=True)
    text = torch.randn(1, 2, 4)
    with (
        mock.patch("method.objectives.tbsm.F.cosine_similarity", side_effect=AssertionError("training cosine metric")),
        mock.patch.object(model, "_prepare_conditioned_batch", return_value=(clean, None, None, text, None)),
        mock.patch.object(model, "_simulation_steps", return_value=1),
        mock.patch.object(model, "backward_simulation", return_value=(fake, [torch.ones(1, 1)])) as rollout,
    ):
        metrics, gen, track = model._compute_step({}, 1)
    assert rollout.call_count == 1  # lambda=0 does not generate reference samples
    assert set(metrics) == {f"{loss}_{i}" for loss in ("generator", "tracker") for i in range(3)}
    assert torch.isfinite(gen) and torch.isfinite(track)
    gen.backward(retain_graph=True)
    assert fake.grad.abs().sum() > 0 and torch.isfinite(fake.grad).all()
    assert all(p.grad is None for p in model.matchers.parameters())
    old_grad = fake.grad.clone()
    track.backward()
    torch.testing.assert_close(fake.grad, old_grad)
    for matcher in model.matchers:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in matcher.tracker.parameters())


class ProjectedTinyWan(nn.Module):
    dim = 4
    num_layers = 16
    patch_size = (1, 1, 1)
    _cp_group = None

    def __init__(self):
        super().__init__()
        config = LoRAConfig(enabled=True, rank=1)
        self.text_proj = LoRALinear(nn.Linear(4, 4), config)
        self.input_proj = LoRALinear(nn.Linear(4, 4), config)
        with torch.no_grad():
            for module in (self.text_proj, self.input_proj):
                module.lora_A.fill_(0.2)
                module.lora_B.fill_(0.3)
        self.project_calls = []
        self.feature_contexts = []

    def project_text(self, text):
        self.project_calls.append((self.text_proj.lora_enabled, torch.is_grad_enabled()))
        return self.text_proj(text)

    def forward_features(
        self, x_B_C_T_H_W, timesteps_B_T, crossattn_emb, *,
        return_layers, skip_cp_input_broadcast, context_B_L_D=None,
    ):
        if context_B_L_D is None:
            context_B_L_D = self.project_text(crossattn_emb)
        self.feature_contexts.append(context_B_L_D)
        tokens = self.input_proj(x_B_C_T_H_W.flatten(2).transpose(1, 2))
        context = context_B_L_D.mean(1, keepdim=True).tanh()
        time = timesteps_B_T.reshape(-1, 1, 1) / 1000
        return {
            layer: (tokens * (1 + layer / 10) + context * time).tanh()
            for layer in return_layers
        }


def make_projected_model(*, lam=0.0):
    model = make_model()
    model.net = ProjectedTinyWan()
    for index, matcher in enumerate(model.matchers):
        matcher.lam = lam
        matcher.representor = LatentDiTRepresentor(
            layers=(7 + 4 * index,),
        )
        matcher.representor.bind_model(model.net)
    return model


def test_noisy_multilayer_extraction_shares_input_and_retains_gradient():
    model = make_projected_model()
    latent = torch.randn(2, 4, 2, 4, 4, requires_grad=True)
    with mock.patch.object(model.net, "forward_features", wraps=model.net.forward_features) as forward:
        values = model._represent_conditioned(
            latent, torch.randn(2, 2, 4), requires_grad=True,
            timestep=torch.tensor([[100.], [600.]]), feature_noise=torch.zeros_like(latent),
        )
    assert forward.call_count == 1
    call = forward.call_args.kwargs
    assert tuple(call["return_layers"]) == (7, 11, 15)
    assert call["timesteps_B_T"].shape == (2, 1)
    assert not torch.equal(call["x_B_C_T_H_W"], latent)
    sum(value.square().mean() for value in values).backward()
    assert torch.isfinite(latent.grad).all() and latent.grad.abs().sum() > 0


def test_different_noise_policies_are_rejected_before_teacher_extraction():
    model = make_model()
    model.matchers[1].representor.feature_input_signature = ("noisy", (200., 700.), 1.)
    with pytest.raises(ValueError, match="share one noise-time policy"):
        model._represent_conditioned(
            torch.randn(2, 4, 2, 4, 4), torch.randn(2, 2, 4), requires_grad=False,
        )
    assert all(not matcher.representor.calls for matcher in model.matchers)


@pytest.mark.parametrize("layers", [(), (7, 11), (7, 7)])
def test_invalid_field_layers_are_rejected_before_teacher_extraction(layers):
    model = make_model()
    model.matchers[0].representor.layers = layers
    with pytest.raises(ValueError, match="layers must contain exactly one"):
        model._represent_conditioned(
            torch.randn(2, 4, 2, 4, 4), torch.randn(2, 2, 4), requires_grad=False,
        )
    assert all(not matcher.representor.calls for matcher in model.matchers)


def test_fields_cannot_fall_back_to_independent_teacher_extractors():
    model = make_model()
    model.matchers[0].representor.extract_latent_tokens_for_layers = None
    with pytest.raises(TypeError, match="shared layer extraction"):
        model._represent_conditioned(
            torch.randn(2, 4, 2, 4, 4), torch.randn(2, 2, 4), requires_grad=False,
        )
    assert all(not matcher.representor.calls for matcher in model.matchers)


@pytest.mark.parametrize("lam", [0.0, 0.9])
def test_teacher_context_reuse_preserves_training_losses_and_gradients(lam):
    torch.manual_seed(17)
    actual = make_projected_model(lam=lam)
    baseline = copy.deepcopy(actual)
    clean, fake_input, reference = (torch.randn(1, 4, 2, 4, 4) for _ in range(3))
    text = torch.randn(1, 2, 4)

    rng_state = torch.get_rng_state().clone()

    def run(model, reuse_context):
        torch.set_rng_state(rng_state)
        fake = fake_input.clone().requires_grad_(True)
        trajectory = [torch.ones(1, 1)]
        with (
            nullcontext() if reuse_context else mock.patch.object(
                model, "_project_teacher_context", return_value=None
            ),
            mock.patch.object(model, "_prepare_conditioned_batch", return_value=(clean, None, None, text, None)),
            mock.patch.object(model, "_simulation_steps", return_value=1),
            mock.patch.object(model, "_synchronized_seed", return_value=23),
            mock.patch.object(model, "backward_simulation", side_effect=[
                (fake, trajectory), (reference, trajectory),
            ]),
        ):
            metrics, gen, track = model._compute_step({}, 1)
        gen.backward(retain_graph=True)
        assert fake.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.matchers.parameters())
        generator_gradient = fake.grad.clone()
        track.backward()
        torch.testing.assert_close(fake.grad, generator_gradient, rtol=0, atol=0)
        assert all(p.grad is None for p in model.net.parameters())
        assert model.net.text_proj.lora_enabled and model.net.input_proj.lora_enabled
        gradients = {
            name: None if p.grad is None else p.grad.clone()
            for name, p in model.matchers.named_parameters()
        }
        return metrics, gen.detach(), track.detach(), generator_gradient, gradients

    expected = run(baseline, False)
    observed = run(actual, True)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    extraction_count = 3 if lam > 0 else 2
    assert len(baseline.net.project_calls) == extraction_count
    assert all(not lora_enabled for lora_enabled, _ in baseline.net.project_calls)
    assert actual.net.project_calls == [(False, False)]
    contexts = actual.net.feature_contexts
    assert len(contexts) == extraction_count
    assert all(context is contexts[0] and not context.requires_grad for context in contexts)


def test_teacher_context_reuse_preserves_validation_metrics():
    torch.manual_seed(18)
    actual = make_projected_model()
    baseline = copy.deepcopy(actual)
    clean, fake = (torch.randn(1, 4, 2, 4, 4) for _ in range(2))
    text = torch.randn(1, 2, 4)

    def run(model, reuse_context):
        torch.manual_seed(411)
        with (
            nullcontext() if reuse_context else mock.patch.object(
                model, "_project_teacher_context", return_value=None
            ),
            mock.patch.object(model, "_prepare_conditioned_batch", return_value=(clean, None, None, text, None)),
            mock.patch.object(model, "backward_simulation", return_value=(fake, None)),
        ):
            return model.validation_step({}, 1)

    torch.testing.assert_close(run(actual, True), run(baseline, False), rtol=0, atol=0)
    assert actual.net.project_calls == [(False, False)]
    assert baseline.net.project_calls == [(False, False)] * 2


def test_video_representation_path_does_not_project_teacher_text():
    model = make_projected_model()
    for matcher in model.matchers:
        matcher.representor.input_domain = "video"
    latent = torch.randn(1, 4, 2, 4, 4, requires_grad=True)
    text = torch.randn(1, 2, 4)
    outputs = (latent.flatten(2).transpose(1, 2),)
    with mock.patch.object(model, "_represent", return_value=outputs) as represent:
        context = model._project_teacher_context(text)
        observed = model._represent_conditioned(
            latent, text, requires_grad=True, projected_context=context
        )
    assert context is None and observed is outputs
    assert model.net.project_calls == []
    represent.assert_called_once_with(latent, requires_grad=True)


def test_bad_pool_and_mixed_domains_are_rejected():
    model = make_model()
    with pytest.raises(ValueError, match="divisible"):
        model._representation_grids(torch.zeros(1, 4, 2, 3, 4))
    model.matchers[1].representor.input_domain = "video"
    with pytest.raises(ValueError, match="mix"):
        model._represent_conditioned(torch.zeros(1, 4, 2, 4, 4), None, requires_grad=False)


def test_stateless_representor_tracker_moves_before_distributed_broadcast():
    model = make_model()
    model.net.text_dim = 4
    model.tensor_kwargs = {"device": "meta"}
    model.fsdp_device_mesh = object()

    def assert_device(tracker, mesh):
        assert mesh is model.fsdp_device_mesh
        assert all(p.device.type == "meta" for p in tracker.parameters())

    with (
        mock.patch("method.models.representation_base.broadcast_unsharded_model_states", side_effect=assert_device) as broadcast,
        mock.patch("method.models.representation_base.fully_shard") as shard,
    ):
        model._initialize_trackers()
    assert broadcast.call_count == shard.call_count == 3


def test_formal_recipe(monkeypatch):
    from third_party.imaginaire import config as imaginaire_config

    config_type = imaginaire_config.Config

    def cpu_config(*args, **kwargs):
        cfg = config_type(*args, **kwargs)
        # CPU-only test environments omit Megatron. Supply only its topology
        # metadata; no distributed/model execution is mocked by this test.
        if cfg.model_parallel is None:
            cfg.model_parallel = SimpleNamespace(context_parallel_size=1)
        return cfg

    imports = {}
    if importlib.util.find_spec("megatron") is None:
        core = ModuleType("megatron.core")
        core.ModelParallelConfig = SimpleNamespace
        core.parallel_state = SimpleNamespace(is_initialized=lambda: False)
        imports = {"megatron": ModuleType("megatron"), "megatron.core": core}
    # Restore only the injected topology modules. Restoring all sys.modules
    # unloads torchvision while leaving its registered native ops alive, so
    # subsequent recipe imports fail with duplicate Meta kernels.
    for name, module in imports.items():
        monkeypatch.setitem(sys.modules, name, module)
    with mock.patch.object(imaginaire_config, "Config", side_effect=cpu_config):
        from method.configs.experiments.tbsm.wan21_1p3b_latent_dit import make_config
        cfg = make_config()
    assert cfg.model.config.net.dim == 1536
    assert cfg.model.config.net.context_parallel_backend == "ring"
    assert cfg.model.config.net.sac_config.mode == "none"
    assert cfg.model_parallel.context_parallel_size == 8
    assert cfg.trainer.grad_accum_iter * cfg.dataloader_train.batch_size == 32
    assert cfg.trainer.max_iter == 8000
    for matcher, layer in zip(cfg.model.config.matchers, (7, 11, 15)):
        assert tuple(matcher["representor"]["layers"]) == (layer,)
        assert matcher["params"]["track_weight"] == 1.0
        assert matcher["params"]["intra_weight"] == 0.0
        assert "use_potential_grad" not in matcher["tracker"]


def test_training_rejects_mismatched_latent_noise_policies():
    model = make_model()
    model.matchers[1].representor.feature_input_signature = ("noisy", (200., 700.), 1.)
    with pytest.raises(ValueError, match="share one noise-time policy"):
        model._paired_feature_kwargs(torch.zeros(1, 4, 2, 4, 4))
