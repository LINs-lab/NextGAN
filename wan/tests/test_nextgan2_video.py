"""Real native optimizer closures with tiny assets; no Wan weights needed."""

import copy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from method.objectives.nextgan2 import NextGAN2Scattering
from method.models.nextgan2 import NextGAN2VideoModel
from fixtures.nextgan2_runtime import (
    IdentityRepresentor,
    TinyVideo,
    batch,
    make_trainer,
)


def make_field():
    field = NextGAN2Scattering(
        IdentityRepresentor(),
        tracker=dict(
            hidden_dim=12, time_dim=8, depth=1, num_heads=2, compute_dtype="fp32"
        ),
    )
    field.init_tracker(4)
    return field


def test_raw_bearing_preserves_magnitude_and_rejects_retired_options():
    field = make_field()
    real = torch.tensor([[[3.0, 4.0]]])
    fake = torch.zeros_like(real)
    torch.testing.assert_close(field._bearing(real, fake), real)
    torch.testing.assert_close(field._bearing(real * 2, fake), real * 2)
    assert field.loss_weight == 1 and not hasattr(field.tracker, "use_potential_grad")
    for name in ("lam", "rho", "normalize_v", "generator_tracker_query"):
        assert not hasattr(field, name)
    with pytest.raises(RuntimeError, match="separate tracker and generator phases"):
        field.compute_loss()
    for options in [
        dict(normalize_v=False),
        dict(intra_weight=0.0),
        dict(track_weight=1.0),
        dict(generator_tracker_query="interpolation"),
        dict(loss_weight=1.0),
    ]:
        with pytest.raises(TypeError):
            NextGAN2Scattering(
                IdentityRepresentor(), tracker=dict(compute_dtype="fp32"), **options
            )
    with pytest.raises(TypeError, match="use_potential_grad"):
        NextGAN2Scattering(
            IdentityRepresentor(), tracker=dict(use_potential_grad=False)
        )


@pytest.mark.parametrize("options", [
    {"unknown_tracker_option": True},
    {"feat_dim": 4},
    {"text_dim": 4},
])
def test_direct_field_construction_validates_current_tracker_schema_without_rng(options):
    from method.objectives.tbsm import RepresentationScattering

    for create in (
        lambda: NextGAN2Scattering(IdentityRepresentor(), tracker=options),
        lambda: RepresentationScattering(IdentityRepresentor(), 0.9, 0.9, options),
    ):
        state = torch.get_rng_state().clone()
        with pytest.raises(TypeError):
            create()
        torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)


def test_model_constructor_accepts_structured_cli_config():
    from omegaconf import OmegaConf
    from third_party.imaginaire.lazy_config import LazyCall as L, instantiate
    from method.models.nextgan2 import NextGAN2VideoConfig
    from method.models.representation_base import WanRepresentationModel

    cfg = OmegaConf.structured(
        NextGAN2VideoConfig(
            net=L(nn.Identity)(),
            tokenizer=L(nn.Identity)(),
            conditioner=L(nn.Identity)(),
            matchers=[],
            max_simulation_steps=4,
        ),
        flags={"allow_objects": True},
    )

    def tiny_base(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.net = nn.Linear(4, 4)

    with mock.patch.object(WanRepresentationModel, "__init__", tiny_base):
        model = instantiate(L(NextGAN2VideoModel)(config=cfg, _recursive_=False))
        assert (
            int(model.nextgan2_version) == 2 and int(model.generator_ema.updates) == 0
        )
        cfg.decoder_pipeline_stages = 2
        with pytest.raises(ValueError):
            instantiate(L(NextGAN2VideoModel)(config=cfg, _recursive_=False))


class TinyNextGAN2(NextGAN2VideoModel):
    _prepare_conditioned_batch = TinyVideo._prepare_conditioned_batch

    def __init__(self):
        TinyVideo.__init__(self)
        self.matchers = nn.ModuleList([make_field()])
        from method.representations.latent_dit import LatentDiTRepresentor

        policy = LatentDiTRepresentor(layers=(0,))
        representor = self.matchers[0].representor
        representor.feature_input_signature = policy.feature_input_signature
        representor.sample_noise_timesteps = policy.sample_noise_timesteps
        self.optimizer_dict["tracker"] = torch.optim.AdamW(
            self.matchers[0].tracker.parameters(), lr=1e-3
        )
        self.scheduler_dict["tracker"] = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer_dict["tracker"], lr_lambda=lambda _: 1.0
        )
        self.config.max_simulation_steps = 4
        self._trainer_grad_accum_iter = 1
        self._shared_batches = []
        self.rollouts = []
        self.recomputed = 0
        self.register_buffer("nextgan2_version", torch.tensor(2, dtype=torch.int64))

    def backward_simulation(self, *args, **kwargs):
        self.rollouts.append(kwargs["n_steps"])
        # Only replace the Wan backbone; the production shared T/G graph,
        # features, objectives, trainer and optimizer steps remain active.
        kwargs["n_steps"] = 1
        output, trajectory = TinyVideo.backward_simulation(self, *args, **kwargs)
        if kwargs.get("return_artifacts"):
            return SimpleNamespace(
                output=output,
                trajectory=trajectory,
                pre_final_latent=kwargs["initial_noise"],
            )
        return output, trajectory

    def backward_simulation_from_prefix(
        self, condition, uncondition, prefix, trajectory
    ):
        self.recomputed += 1
        output, _ = TinyVideo.backward_simulation(
            self,
            condition,
            uncondition,
            prefix.size(),
            n_steps=1,
            with_grad=True,
            initial_noise=prefix,
        )
        return SimpleNamespace(output=output)


def run_cycle(model, iteration, accumulation=1, amp=False):
    model.set_gradient_accumulation_steps(accumulation)
    trainer = make_trainer()
    trainer.config.trainer.grad_accum_iter = accumulation
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    read = 0
    for cursor in range(2 * accumulation):
        data = model.replay_training_batch(cursor)
        if data is None:
            data = batch(iteration * accumulation + read)
            read += 1
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            out, loss, next_cursor = trainer.training_step(
                model, scaler, data, iteration, cursor
            )
        assert next_cursor == (cursor + 1) % (2 * accumulation)
        assert torch.isfinite(loss)
    assert read == accumulation and not model._shared_batches
    return out


@pytest.mark.parametrize("accumulation", [1, 2, 4])
@pytest.mark.parametrize("amp", [False, True])
def test_shared_cycle_native_trainer_and_accumulation(accumulation, amp):
    torch.manual_seed(45)
    model = TinyNextGAN2()
    initial_g = model.net.weight.detach().clone()
    initial_t = model.matchers[0].tracker.out_proj.weight.detach().clone()
    for iteration in range(4):
        out = run_cycle(model, iteration, accumulation, amp)
        assert all(not value.requires_grad for value in out.values())
    assert model.rollouts == [s for s in (1, 2, 3, 4) for _ in range(accumulation)]
    assert len(model.events) == 4 * accumulation * (1 if accumulation == 1 else 2)
    assert model.recomputed == (0 if accumulation == 1 else 4 * accumulation)
    assert model.generator_ema.updates.item() == 4
    assert all(scheduler.last_epoch == 4 for scheduler in model.scheduler_dict.values())
    assert not torch.equal(initial_g, model.net.weight)
    assert not torch.equal(initial_t, model.matchers[0].tracker.out_proj.weight)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_raw_bearing_and_both_generator_gradient_paths():
    field = make_field()
    real = torch.randn(2, 3, 4, dtype=torch.float64)
    fake = torch.randn_like(real, requires_grad=True)
    torch.testing.assert_close(field._bearing(real, fake), real - fake, rtol=0, atol=0)
    alpha = 0.37
    matrix = torch.randn(12, 12, dtype=torch.float64)

    def objective(value):
        h = field._bearing(real, value)
        query = alpha * real + (1 - alpha) * value
        v = (query.flatten(1) @ matrix).view_as(value)
        return (2 * v * h - v.square()).mean()

    assert torch.autograd.gradcheck(objective, (fake,), eps=1e-6, atol=1e-5)
    gradient = torch.autograd.grad(objective(fake), fake)[0]
    h = real - fake
    v = ((alpha * real + (1 - alpha) * fake).flatten(1) @ matrix).view_as(fake)
    expected = (
        2 * (h - v).flatten(1) @ matrix.T * (1 - alpha) - 2 * v.flatten(1)
    ) / fake.numel()
    torch.testing.assert_close(gradient, expected.view_as(fake))


def test_g_uses_updated_tracker_and_keeps_feature_statistics_fixed():
    model = TinyNextGAN2()
    trainer = make_trainer()
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    data = batch(0)
    _, _, cursor = trainer.training_step(model, scaler, data, 0, 0)
    assert cursor == 1 and model.net.weight.grad is None
    frozen = copy.deepcopy(model.matchers.state_dict())
    seen = []
    handle = model.matchers[0].tracker.register_forward_pre_hook(
        lambda module, inputs: seen.append(module.out_proj.weight.detach().clone())
    )
    try:
        trainer.training_step(
            model, scaler, model.replay_training_batch(cursor), 0, cursor
        )
    finally:
        handle.remove()
    torch.testing.assert_close(
        seen[0], frozen["0.tracker.out_proj.weight"], rtol=0, atol=0
    )
    for key, value in model.matchers.state_dict().items():
        torch.testing.assert_close(value, frozen[key], rtol=0, atol=0)


def test_noisy_single_layer_features_keep_input_gradient_and_restore_student_lora():
    from test_tbsm_latent_dit import ProjectedTinyWan
    from method.representations.latent_dit import LatentDiTRepresentor

    torch.manual_seed(37)
    model = TinyNextGAN2()
    model.net = ProjectedTinyWan()
    representor = LatentDiTRepresentor(layers=(11,), feat_dim=4)
    representor.bind_model(model.net)
    field = model.matchers[0]
    field.representor = representor
    nn.init.normal_(field.tracker.out_proj.weight, std=0.1)
    latent = torch.randn(2, 4, 2, 2, 2, requires_grad=True)
    text = torch.randn(2, 2, 4)
    features = model._represent_conditioned(
        latent,
        text,
        requires_grad=True,
        timestep=torch.full((2,), 500.0),
        feature_noise=torch.randn_like(latent),
    )[0]
    assert all(m.lora_enabled for m in (model.net.text_proj, model.net.input_proj))
    assert len(model.net.feature_contexts) == 1
    assert all(not enabled for enabled, _ in model.net.project_calls)
    real = torch.randn_like(features)
    field._features(real, features, generator_phase=False)
    loss, _ = field.compute_generator_loss(
        real, features, text, token_grid_shape=(2, 2, 2)
    )
    loss.backward()
    assert torch.isfinite(latent.grad).all() and latent.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.net.parameters())
    assert all(p.grad is None for p in field.tracker.parameters())


def test_native_dcp_restores_both_optimizers_ema_and_next_cycle(tmp_path):
    from method.checkpointing.dcp import ModelWrapper, OptimizerWrapper
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

    original = TinyNextGAN2()
    run_cycle(original, 0, accumulation=2)
    saved = {"model": ModelWrapper(original).state_dict()}
    for key, optimizer in original.optimizer_dict.items():
        saved["optim_" + key] = OptimizerWrapper(
            original.model_dict()[key], optimizer
        ).state_dict()
        saved["scheduler_" + key] = original.scheduler_dict[key].state_dict()
    saved["trainer"] = {"iteration": 1}
    for key, state in saved.items():
        dcp.save(state, checkpoint_id=tmp_path / key)
    restored = TinyNextGAN2()
    wrapper = ModelWrapper(restored, strict=True)
    state = wrapper.state_dict()
    dcp.load(
        state,
        checkpoint_id=tmp_path / "model",
        planner=DefaultLoadPlanner(allow_partial_load=False),
    )
    wrapper.load_state_dict(state)
    for key, optimizer in restored.optimizer_dict.items():
        OptimizerWrapper(restored.model_dict()[key], optimizer).load_from_reader(
            FileSystemReader(tmp_path / ("optim_" + key)),
            DefaultLoadPlanner(allow_partial_load=False),
        )
        state = restored.scheduler_dict[key].state_dict()
        dcp.load(state, checkpoint_id=tmp_path / ("scheduler_" + key))
        restored.scheduler_dict[key].load_state_dict(state)
    rng = torch.get_rng_state()
    run_cycle(original, 1, accumulation=2)
    torch.set_rng_state(rng)  # Native Wan DCP does not restore RNG or data cursor.
    run_cycle(restored, 1, accumulation=2)
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    for optimizer in restored.optimizer_dict.values():
        assert all(state["step"].item() == 2 for state in optimizer.state.values())
    legacy = {
        key: value
        for key, value in saved["model"].items()
        if not key.endswith("nextgan2_version")
    }
    with pytest.raises(RuntimeError):
        ModelWrapper(TinyNextGAN2(), strict=True).load_state_dict(legacy)


@pytest.mark.parametrize("accumulation", [1, 2])
def test_paired_noise_time_reaches_both_endpoints_and_replayed_g(accumulation):
    from method.representations.latent_dit import LatentDiTRepresentor

    model = TinyNextGAN2()
    r = LatentDiTRepresentor(layers=(0,))
    representor = model.matchers[0].representor
    representor.feature_input_signature = r.feature_input_signature
    representor.sample_noise_timesteps = r.sample_noise_timesteps
    observed = []
    noises = []
    original = model._represent_conditioned

    def capture(*args, **kwargs):
        observed.append(kwargs["timestep"].clone())
        noises.append(kwargs.pop("feature_noise").clone())
        kwargs.pop("timestep")
        return original(*args, **kwargs)

    model._represent_conditioned = capture
    out = run_cycle(model, 0, accumulation)
    assert out["paired_feature_noise"] == 1
    for offset in range(0, len(observed), 2):
        torch.testing.assert_close(
            observed[offset], observed[offset + 1], rtol=0, atol=0
        )
        torch.testing.assert_close(noises[offset], noises[offset + 1], rtol=0, atol=0)
    if accumulation > 1:
        for i in range(2 * accumulation):
            torch.testing.assert_close(
                observed[i], observed[i + 2 * accumulation], rtol=0, atol=0
            )
            torch.testing.assert_close(
                noises[i], noises[i + 2 * accumulation], rtol=0, atol=0
            )


@pytest.mark.parametrize("accumulation", [2, 4])
def test_common_epsilon_is_exactly_replayed_real_fake_and_t_g(accumulation):
    from method.representations.latent_dit import LatentDiTRepresentor

    m = TinyNextGAN2()
    rep = LatentDiTRepresentor(layers=(0,))
    field = m.matchers[0].representor
    field.feature_input_signature = rep.feature_input_signature
    field.sample_noise_timesteps = rep.sample_noise_timesteps
    original = m._represent_conditioned
    events = []

    def capture(latent, text, **kwargs):
        t = kwargs.pop("timestep")
        eps = kwargs.pop("feature_noise")
        events.append((t.clone(), eps.clone(), eps.data_ptr()))
        strength = t.reshape((-1,) + (1,) * (latent.ndim - 1)) / 1000
        mixed = (1 - strength) * latent + strength * eps
        return original(mixed, text, **kwargs)

    m._represent_conditioned = capture
    before = m.net.weight.detach().clone()
    run_cycle(m, 0, accumulation=accumulation)
    assert not torch.equal(before, m.net.weight.detach())
    assert len(events) == 4 * accumulation
    for i in range(0, len(events), 2):
        torch.testing.assert_close(events[i][0], events[i + 1][0], rtol=0, atol=0)
        torch.testing.assert_close(events[i][1], events[i + 1][1], rtol=0, atol=0)
        assert events[i][2] == events[i + 1][2]
    for a, b in zip(events[: 2 * accumulation], events[2 * accumulation :]):
        torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
        torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)
        assert a[2] == b[2]
    assert all(
        float(x.grad.abs().sum()) > 0 for x in m.net.parameters() if x.grad is not None
    )
