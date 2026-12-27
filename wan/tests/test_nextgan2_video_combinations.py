"""Clean external-encoder fields through native NextGAN2 training and DCP."""

import copy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.api import CheckpointException

from fixtures.nextgan2_runtime import batch, make_trainer
from method.checkpointing.dcp import ModelWrapper
from method.checkpointing.distributed import VideoCheckpointer
from method.configs.builders.nextgan2 import make_video_combination_config
from method.models.nextgan2 import NextGAN2VideoModel
from method.models.representation_base import WanRepresentationModel
from method.objectives.nextgan2 import NextGAN2Scattering
from method.objectives.parameter_ema import TrainableParameterEMA
from method.runtime.decoder import VideoDecoderBackend
from scripts.preflight import prepare_checkpoint_inference
from test_nextgan2_checkpoint_chain import assert_same
from test_nextgan2_video import TinyNextGAN2


COMBINATIONS = {
    2: "internvideo_next_dinov3",
    3: "dinov3_vjepa2_videomaev2",
}


class _VideoTokenizer(nn.Module):
    @staticmethod
    def get_pixel_num_frames(latent_frames):
        return latent_frames


class _VideoDecoder:
    """Small differentiable decoder implementing the actual backend protocol."""

    supports_higher_order_latent_gradients = True

    def __init__(self):
        self.projection = torch.tensor([
            [0.20, -0.10, 0.15, 0.05],
            [-0.05, 0.20, 0.10, -0.15],
            [0.10, 0.05, -0.20, 0.15],
        ])
        self.calls = []
        self.gradients = []

    def decode(self, latents, *, requires_grad):
        self.calls.append((latents.detach().clone(), requires_grad))
        with torch.set_grad_enabled(requires_grad and torch.is_grad_enabled()):
            video = torch.einsum("oc,bcthw->bothw", self.projection, latents).tanh()
            if video.requires_grad:
                video.register_hook(lambda gradient: self.gradients.append(gradient.detach().clone()))
            return video


class _FrozenVideoRepresentor(nn.Module):
    input_domain = "video"

    def __init__(self, index, feat_dim):
        super().__init__()
        self.index = index
        self.feat_dim = feat_dim
        self.encoder = nn.Linear(3, feat_dim)
        self.requires_grad_(False)
        self.eval()
        self.outputs = []
        self.gradients = []

    def token_grid_shape(self, video):
        if self.index == 1:
            return int(video.shape[2]), 1, 1
        return (1 if self.index == 2 else int(video.shape[2])), 2, 2

    def extract_tokens(self, video, requires_grad):
        assert not self.training
        with torch.set_grad_enabled(requires_grad and torch.is_grad_enabled()):
            if self.index == 1:
                video = video.mean((-1, -2), keepdim=True)
            elif self.index == 2:
                video = video.mean(2, keepdim=True)
            pixels = video.flatten(2).transpose(1, 2)
            tokens = self.encoder(pixels).tanh()
            self.outputs.append(tokens.detach().clone())
            if tokens.requires_grad:
                tokens.register_hook(lambda gradient: self.gradients.append(gradient.detach().clone()))
            return tokens


class _VideoNextGAN2(TinyNextGAN2):
    """Only Wan/assets are tiny; feature dispatch, losses and trainer are native."""

    def __init__(self, fields):
        super().__init__()
        self.config.decoder_pipeline_stages = 1
        self.config.decoder_pipeline_input_shape = None
        self.tokenizer = _VideoTokenizer()
        self.decoder = _VideoDecoder()
        assert isinstance(self.decoder, VideoDecoderBackend)
        self.set_decoder_backend(self.decoder)
        self.matchers = nn.ModuleList()
        for index, feat_dim in enumerate((3, 5, 7)[:fields]):
            field = NextGAN2Scattering(
                _FrozenVideoRepresentor(index, feat_dim),
                tracker=dict(
                    hidden_dim=12, time_dim=8, depth=1, num_heads=2,
                    compute_dtype="fp32",
                ),
                ema_beta=0.5,
                tracker_init_seed=42000 + index,
            )
            field.init_tracker(text_dim=4)
            self.matchers.append(field)
        self.optimizer_dict["tracker"] = torch.optim.AdamW(
            (parameter for field in self.matchers for parameter in field.tracker.parameters()),
            lr=1e-3,
        )
        self.scheduler_dict["tracker"] = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer_dict["tracker"], lr_lambda=lambda _: 1.0,
        )
        self.feature_queries = []
        self.rollout_outputs = []
        self.noise_draws = []
        self.generator_gradients = []
        self.net.weight.register_hook(
            lambda gradient: self.generator_gradients.append(gradient.detach().clone())
        )

    def _synchronized_randn_like(self, value):
        self.noise_draws.append(tuple(value.shape))
        return super()._synchronized_randn_like(value)

    def _represent_conditioned(self, latents, text, **kwargs):
        self.feature_queries.append((kwargs.get("timestep"), kwargs.get("feature_noise")))
        return super()._represent_conditioned(latents, text, **kwargs)

    def backward_simulation(self, *args, **kwargs):
        result = super().backward_simulation(*args, **kwargs)
        output = result.output if kwargs.get("return_artifacts") else result[0]
        self.rollout_outputs.append(output.detach().clone())
        return result

    def backward_simulation_from_prefix(self, *args, **kwargs):
        result = super().backward_simulation_from_prefix(*args, **kwargs)
        self.rollout_outputs.append(result.output.detach().clone())
        return result


def _stats(model):
    return tuple({name: getattr(field, name).detach().clone()
                  for name in ("mu_ema", "x2_ema", "_ema_inited")}
                 for field in model.matchers)


def _run_video_cycle(model, iteration, accumulation, *, scaler=None):
    model.set_gradient_accumulation_steps(accumulation)
    trainer = make_trainer()
    trainer.config.trainer.grad_accum_iter = accumulation
    scaler = scaler if scaler is not None else torch.amp.GradScaler("cpu", enabled=False)
    observed_batches = []
    metrics = []
    first_decode = len(model.decoder.calls)
    first_noise = len(model.noise_draws)
    first_rollout = len(model.rollout_outputs)
    first_query = len(model.feature_queries)
    expected_stats = _stats(model)
    tracker_state = None
    for cursor in range(2 * accumulation):
        data = model.replay_training_batch(cursor)
        if cursor < accumulation:
            assert data is None
            data = batch(iteration * accumulation + cursor)
            observed_batches.append(data)
        else:
            assert data is observed_batches[cursor - accumulation]
        out, loss, next_cursor = trainer.training_step(
            model, scaler, data, iteration, cursor,
        )
        assert torch.isfinite(loss)
        assert next_cursor == (cursor + 1) % (2 * accumulation)
        assert "feature_time" not in out and out["paired_feature_noise"].item() == 0
        metrics.append(copy.deepcopy(out))
        if cursor < accumulation:
            cached = model._shared_batches[cursor]
            assert cached["batch"] is data
            assert cached["feature_timestep"] is None and cached["feature_noise"] is None
            assert model.net.weight.grad is None
            for index, field in enumerate(model.matchers):
                # One update per real T batch; fake/G features never update EMA.
                real = field.representor.outputs[-2].float()
                mean, second = real.mean((0, 1)), real.square().mean((0, 1))
                old = expected_stats[index]
                target_mu = torch.lerp(old["mu_ema"], mean, 0.5) if old["_ema_inited"].item() else mean
                target_x2 = torch.lerp(old["x2_ema"], second, 0.5) if old["_ema_inited"].item() else second
                torch.testing.assert_close(field.mu_ema, target_mu)
                torch.testing.assert_close(field.x2_ema, target_x2)
                assert field._ema_inited.item()
            expected_stats = _stats(model)
            if cursor == accumulation - 1:
                tracker_state = copy.deepcopy(model.matchers.state_dict())
        else:
            assert_same(_stats(model), expected_stats)
            assert_same(model.matchers.state_dict(), tracker_state)
    assert not model._shared_batches
    assert len(model.noise_draws) - first_noise == accumulation  # rollout only
    assert all(time is None and noise is None
               for time, noise in model.feature_queries[first_query:])
    decode_calls = model.decoder.calls[first_decode:]
    rollouts = model.rollout_outputs[first_rollout:]
    assert len(decode_calls) == (2 if accumulation == 1 else 4) * accumulation
    assert len(rollouts) == (1 if accumulation == 1 else 2) * accumulation
    for index, data in enumerate(observed_batches):
        assert_same(decode_calls[2 * index][0], data["latents"])
        assert_same(decode_calls[2 * index + 1][0], rollouts[index])
        if accumulation > 1:
            offset = 2 * accumulation + 2 * index
            assert_same(decode_calls[offset][0], data["latents"])
            assert_same(decode_calls[offset + 1][0], rollouts[accumulation + index])
            assert_same(rollouts[index], rollouts[accumulation + index])
    return metrics


@pytest.mark.parametrize("fields", [2, 3])
@pytest.mark.parametrize("accumulation", [1, 2])
def test_clean_video_fields_share_native_tg_replay_and_gradient_graph(fields, accumulation):
    torch.manual_seed(711)
    model = _VideoNextGAN2(fields)
    original_g = copy.deepcopy(model.net.state_dict())
    original_trackers = [field.tracker.out_proj.weight.detach().clone() for field in model.matchers]
    original_encoders = [copy.deepcopy(field.representor.state_dict()) for field in model.matchers]
    _run_video_cycle(model, 0, accumulation)
    assert not torch.equal(model.net.weight, original_g["weight"])
    assert len(model.generator_gradients) == accumulation
    assert all(torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in model.generator_gradients)
    assert len(model.decoder.gradients) == accumulation
    assert all(grad.abs().sum() > 0 for grad in model.decoder.gradients)
    for index, field in enumerate(model.matchers):
        assert not torch.equal(field.tracker.out_proj.weight, original_trackers[index])
        assert_same(field.representor.state_dict(), original_encoders[index])
        assert len(field.representor.gradients) == accumulation
        assert all(grad.abs().sum() > 0 for grad in field.representor.gradients)
        assert all(not parameter.requires_grad and parameter.grad is None
                   for parameter in field.representor.parameters())
    assert model.recomputed == (accumulation if accumulation > 1 else 0)
    assert model.generator_ema.updates.item() == 1
    assert all(scheduler.last_epoch == 1 for scheduler in model.scheduler_dict.values())
    assert all(state["step"].item() == 1
               for optimizer in model.optimizer_dict.values() for state in optimizer.state.values())
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.fixture(scope="module")
def video_dcp_group(tmp_path_factory):
    if not dist.is_gloo_available():
        pytest.skip("Gloo is required")
    assert not dist.is_initialized()
    path = tmp_path_factory.mktemp("nextgan2-video-dcp") / "rendezvous"
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=path.as_uri(),
                            timeout=timedelta(seconds=30))
    try:
        yield
    finally:
        dist.destroy_process_group()


class _SamplingVideoNextGAN2(_VideoNextGAN2):
    backward_simulation = NextGAN2VideoModel.backward_simulation


@pytest.mark.parametrize("fields", [2, 3])
@pytest.mark.parametrize("accumulation", [1, 2])
def test_clean_video_fields_full_dcp_next_cycle_and_model_only_ema_sampling(
    video_dcp_group, tmp_path, monkeypatch, fields, accumulation,
):
    torch.manual_seed(1731)
    original = _VideoNextGAN2(fields)
    scaler = torch.amp.GradScaler("cpu", init_scale=64.0, growth_interval=7)
    for iteration in range(2):
        _run_video_cycle(original, iteration, accumulation, scaler=scaler)
    cfg = make_video_combination_config(combination=COMBINATIONS[fields])
    job = SimpleNamespace(path_local=str(tmp_path / "job"))
    checkpointer = VideoCheckpointer(cfg.checkpoint, job)
    saved_model = copy.deepcopy(original.state_dict())
    checkpointer.save(original, original.optimizer_dict, original.scheduler_dict, scaler, iteration=2)
    checkpoint_dir = Path(checkpointer.save_dirname) / "iter_000000002"
    assert {path.name for path in checkpoint_dir.iterdir()} == {
        "model", "optim_net", "optim_tracker", "scheduler_net", "scheduler_tracker", "trainer",
    }
    restored = _VideoNextGAN2(fields)
    restored_scaler = torch.amp.GradScaler("cpu", init_scale=2.0, growth_interval=99)
    iteration = checkpointer.load(restored, restored.optimizer_dict, restored.scheduler_dict, restored_scaler)
    assert iteration == 2 and not restored._shared_batches
    assert_same(restored.state_dict(), saved_model)
    assert_same(restored_scaler.state_dict(), scaler.state_dict())
    for key in original.optimizer_dict:
        assert_same(restored.optimizer_dict[key].state_dict(), original.optimizer_dict[key].state_dict())
        assert_same(restored.scheduler_dict[key].state_dict(), original.scheduler_dict[key].state_dict())
    # RNG and deterministic batch IDs are explicitly aligned by this driver;
    # native DCP does not save RNG or the data cursor.
    rng = torch.get_rng_state()
    expected = _run_video_cycle(original, iteration, accumulation, scaler=scaler)
    torch.set_rng_state(rng)
    actual = _run_video_cycle(restored, iteration, accumulation, scaler=restored_scaler)
    assert_same(actual, expected)
    assert_same(restored.state_dict(), original.state_dict())
    assert_same(restored_scaler.state_dict(), scaler.state_dict())
    for key in original.optimizer_dict:
        assert_same(restored.optimizer_dict[key].state_dict(), original.optimizer_dict[key].state_dict())
        assert_same(restored.scheduler_dict[key].state_dict(), original.scheduler_dict[key].state_dict())

    cfg.checkpoint.keys_not_to_resume = ["model"]
    cfg.checkpoint.only_load_scheduler_state = True
    prepare_checkpoint_inference(cfg, checkpoint_dir, num_frames=81)
    assert len(cfg.model.config.matchers) == fields
    inference = _SamplingVideoNextGAN2(fields).eval()
    with monkeypatch.context() as lifecycle:
        lifecycle.setattr(WanRepresentationModel, "on_train_start", lambda *_args, **_kwargs: None)
        inference.on_train_start()
    infer_cp = VideoCheckpointer(cfg.checkpoint, job)
    assert infer_cp.keys_to_resume_during_load() == ({"model"}, str(checkpoint_dir))
    loaded = []
    reader = infer_cp.get_storage_reader
    def observe_reader(path):
        loaded.append(Path(path).name)
        return reader(path)
    monkeypatch.setattr(infer_cp, "get_storage_reader", observe_reader)
    assert infer_cp.load(inference) == 0 and loaded == ["model"]
    assert_same(inference.state_dict(), saved_model)
    assert all(not optimizer.state for optimizer in inference.optimizer_dict.values())

    def sampling_backbone(self, *args, **kwargs):
        return self.net(kwargs["initial_noise"]), []
    monkeypatch.setattr(WanRepresentationModel, "backward_simulation", sampling_backbone)
    noise = torch.randn(2, 4)
    raw = copy.deepcopy(inference.net.state_dict())
    samples, _ = inference.backward_simulation(with_grad=False, initial_noise=noise)
    ema = inference.generator_ema
    expected = torch.nn.functional.linear(
        noise, getattr(ema, TrainableParameterEMA._key("weight")),
        getattr(ema, TrainableParameterEMA._key("bias")),
    )
    assert_same(samples, expected)
    assert not torch.equal(samples, inference.net(noise))
    assert_same(inference.net.state_dict(), raw)
    assert_same(inference.state_dict(), saved_model)
    assert not inference.decoder.calls


@pytest.mark.parametrize("fields", [2, 3])
def test_clean_video_model_only_dcp_requires_every_field_statistics(
    video_dcp_group, tmp_path, fields,
):
    source = _VideoNextGAN2(fields)
    state = ModelWrapper(source).state_dict()
    del state[f"matchers.{fields - 1}.mu_ema"]
    checkpoint = tmp_path / "incomplete"
    dcp.save(state, checkpoint_id=checkpoint / "model")
    cfg = make_video_combination_config(combination=COMBINATIONS[fields])
    prepare_checkpoint_inference(cfg, checkpoint, num_frames=81)
    loader = VideoCheckpointer(cfg.checkpoint, SimpleNamespace(path_local=str(tmp_path / "job")))
    with pytest.raises(CheckpointException, match="Missing key"):
        loader.load(_SamplingVideoNextGAN2(fields).eval())
