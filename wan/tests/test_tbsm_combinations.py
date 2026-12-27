"""External TBSM ensembles keep clean-video gradients and native DCP state."""

import copy
import importlib
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from test_trainer_amp import _Callbacks
from torch import nn

from method.backbones.lora import LoRAConfig, LoRALinear
from method.checkpointing.distributed import VideoCheckpointer
from method.configs.builders.representors import (
    make_dinov3_vjepa2_videomaev2_discriminators,
    make_internvideo_next_dinov3_discriminators,
)
from method.configs.builders.tbsm import (
    make_encoder_combination_config,
    make_videomae_config,
)
from method.models.tbsm import TBSMVideoModel
from method.objectives.matcher_factory import build_matchers
from method.runtime.decoder.backend import LocalTokenizerDecoderBackend
from method.training.trainer import VideoTrainer
from scripts.preflight import verify_training_recipe

COMBINATIONS = (
    ("internvideo_next_dinov3", make_internvideo_next_dinov3_discriminators),
    ("dinov3_vjepa2_videomaev2", make_dinov3_vjepa2_videomaev2_discriminators),
)


def _module(combination):
    return f"method.configs.experiments.tbsm.wan21_1p3b_{combination}"


@pytest.mark.parametrize("combination,specs", COMBINATIONS)
def test_public_combination_uses_shared_encoders_and_its_own_tbsm_objective(combination, specs):
    cfg = importlib.import_module(_module(combination)).make_config()
    baseline = make_videomae_config()
    model = cfg.model.config
    verify_training_recipe(cfg, world_size=8)
    assert cfg.model._target_ is TBSMVideoModel
    assert (model.net.dim, model.net.num_layers) == (1536, 30)
    assert model.decoder_pipeline_stages == 1
    assert model.decoder_pipeline_cuts is model.decoder_pipeline_input_shape is None
    assert model.tokenizer.chunk_duration == 81
    assert model.pretrained_dcp == baseline.model.config.pretrained_dcp
    assert cfg.optimizer == baseline.optimizer
    assert cfg.dataloader_train == baseline.dataloader_train
    assert cfg.dataloader_val == baseline.dataloader_val
    assert cfg.model_parallel == baseline.model_parallel
    assert model.tracker_lr == baseline.model.config.tracker_lr
    assert cfg.job.name != baseline.job.name
    template = baseline.model.config.matchers[0]
    assert len(model.matchers) == len(specs())
    for matcher, spec in zip(model.matchers, specs(), strict=True):
        assert matcher.representor == spec["representor"]
        assert "noise_timestep_range" not in matcher.representor
        assert "noise_flow_shift" not in matcher.representor
        assert matcher.tracker == template.tracker
        assert matcher.params == template.params
        assert "use_potential_grad" not in matcher.tracker
        assert matcher.params == {"intra_weight": 0.9, "track_weight": 0.9}


@pytest.mark.parametrize("combination,specs", COMBINATIONS)
def test_combination_mutations_do_not_leak_to_other_fields_or_factories(combination, specs):
    cfg = make_encoder_combination_config(combination=combination)
    expected = copy.deepcopy(cfg)
    baseline = make_videomae_config()
    baseline_expected = copy.deepcopy(baseline)
    default_specs = copy.deepcopy(specs())
    first = cfg.model.config.matchers[0]
    first.representor.model_path += "/test-only"
    first.tracker.hidden_dim += 1
    first.params.track_weight = 0.25
    assert make_encoder_combination_config(combination=combination) == expected
    assert specs() == default_specs
    assert baseline == baseline_expected
    for other, original in zip(cfg.model.config.matchers[1:], expected.model.config.matchers[1:], strict=True):
        assert other == original


def test_unknown_encoder_combination_is_rejected():
    with pytest.raises(ValueError, match="Unknown TBSM encoder combination"):
        make_encoder_combination_config(combination="not_an_encoder_combination")


@pytest.mark.parametrize("combination,specs", COMBINATIONS)
@pytest.mark.parametrize("entry", ["sample_checkpoint", "sample_gan_checkpoint", "generate_vbench"])
def test_combination_prepares_for_strict_model_only_sampling(combination, specs, entry, tmp_path):
    args = _sampler_args(tmp_path, combination)
    sampler = importlib.import_module("scripts." + entry)
    cfg = sampler.prepare_config(args)[0] if entry == "generate_vbench" else sampler.prepare_config(args, [1, 2, 4])
    assert not cfg.model.config.matchers
    assert cfg.checkpoint.strict_resume and not cfg.checkpoint.load_training_state
    verify_training_recipe(cfg, world_size=8)
    checkpointer = VideoCheckpointer(cfg.checkpoint, cfg.job)
    assert checkpointer.keys_to_resume_during_load() == ({"model"}, str(args.checkpoint))


def _sampler_args(tmp_path, combination):
    return SimpleNamespace(
        config_module=_module(combination), config_file=None,
        checkpoint=tmp_path / "checkpoint", num_frames=81,
        context_parallel_size=1, fsdp_shard_size=1, guidance_scale=1.0,
        unconditional_embedding_path=None, strict_checkpoint=False,
        retain_matchers=False, sigma_max=None, steps=4,
    )


class _VideoEncoder(nn.Module):
    """Frozen CPU stand-in for external weights, retaining the video VJP."""
    feat_dim = 4
    input_domain = "video"

    def __init__(
        self, model_path=None, resize_mode="stretch", clip_batch_size=0,
        compute_dtype="fp32",
    ):
        super().__init__()
        self.projection = nn.Linear(3, 4, bias=False)
        self.inputs = []

    def extract_tokens(self, video, *, requires_grad):
        self.inputs.append((video.detach().clone(), requires_grad))
        with torch.set_grad_enabled(requires_grad):
            return self.projection(video.flatten(2).transpose(1, 2))

    def token_grid_shape(self, video):
        return (2, 2, 2)

    def sample_noise_timesteps(self, *_args):
        raise AssertionError("external video features must not sample latent noise")


class _Tokenizer(nn.Module):
    def decode_differentiable(self, latent):
        return latent[:, :3].tanh()

    def decode(self, latent):
        with torch.no_grad():
            return self.decode_differentiable(latent)

    def get_pixel_num_frames(self, frames):
        return frames


class _TinyTBSM(TBSMVideoModel):
    """Replace Wan, VAE and encoder assets; keep production TBSM and trainer."""
    def __init__(self, cfg):
        nn.Module.__init__(self)
        self.config = copy.deepcopy(cfg.model.config)
        for matcher in self.config.matchers:
            matcher.tracker.update(hidden_dim=12, time_dim=8, depth=1, num_heads=2, compute_dtype="fp32")
        self.net = LoRALinear(nn.Linear(4, 4, bias=False), LoRAConfig(enabled=True, rank=2, alpha=2))
        self.net.text_dim = 4
        self.conditioner = nn.Identity()
        self.tokenizer = _Tokenizer()
        self.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}
        self.precision = torch.float32
        self.fsdp_device_mesh = None
        object.__setattr__(self, "_decoder_backend", LocalTokenizerDecoderBackend(self.tokenizer))
        self.matchers = build_matchers(self.config.matchers, torch.device("cpu"))
        self._initialize_trackers()
        self.init_optimizer_scheduler(cfg.optimizer, cfg.scheduler)

    def _prepare_conditioned_batch(self, batch):
        return batch["latents"], None, None, batch["text"], batch["mask"]

    def backward_simulation(self, _condition, _uncondition, _shape, _steps=None, *, with_grad, initial_noise, **_kwargs):
        with torch.set_grad_enabled(with_grad):
            fake = self.net(initial_noise.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        return fake, [initial_noise.new_full((initial_noise.shape[0], 1), 500.0)]


def _assert_same(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_same(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            _assert_same(a, b)
    else:
        assert actual == expected


def _state(model, scaler):
    return copy.deepcopy({
        "model": model.state_dict(),
        "optim": {key: opt.state_dict() for key, opt in model.optimizer_dict.items()},
        "scheduler": {key: sch.state_dict() for key, sch in model.scheduler_dict.items()},
        "scaler": scaler.state_dict(),
    })


@pytest.fixture
def cpu_checkpoint_group(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group("gloo", rank=0, world_size=1,
                            init_method=(tmp_path / "rendezvous").as_uri(), timeout=timedelta(seconds=30))
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("combination,specs", COMBINATIONS)
def test_clean_video_training_complete_restore_and_sampler_weights(
    combination, specs, monkeypatch, tmp_path, cpu_checkpoint_group,
):
    from method.representations import factory

    for representor_type in ("internvideo_next", "dinov3", "vjepa2", "videomae_v2"):
        monkeypatch.setitem(factory.REPRESENTOR_TYPES, representor_type, _VideoEncoder)
    torch.manual_seed(186)
    cfg = make_encoder_combination_config(combination=combination)
    model = _TinyTBSM(cfg)
    trainer = VideoTrainer.__new__(VideoTrainer)
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(distributed_parallelism="fsdp", grad_accum_iter=1))
    trainer.callbacks = _Callbacks()
    scaler = torch.amp.GradScaler("cpu", init_scale=64.0, growth_interval=2)
    batch = {"latents": torch.randn(2, 4, 2, 2, 2), "text": torch.randn(2, 3, 4),
             "mask": torch.tensor([[True, True, False], [True, True, False]])}
    initial_lora = model.net.lora_B.detach().clone()
    for iteration in range(3):
        _, loss, cursor = trainer.training_step(model, scaler, batch, iteration=iteration)
        assert cursor == 0 and torch.isfinite(loss)
    assert not torch.equal(model.net.lora_B, initial_lora)
    expected_clean_video = (batch["latents"][:, :3].tanh() / 2 + .5).clamp(0, 1)
    for matcher in model.matchers:
        # The first encoder input is the decoded original real latent, without
        # feature-extraction noise; generated/reference samples have their own rollout.
        torch.testing.assert_close(matcher.representor.inputs[0][0], expected_clean_video, rtol=0, atol=0)
        assert matcher.representor.inputs[0][1] is False
        assert any(grad for _, grad in matcher.representor.inputs)
        assert all(parameter.grad is None for parameter in matcher.representor.parameters())
    state = _state(model, scaler)
    checkpointer = VideoCheckpointer(cfg.checkpoint, SimpleNamespace(path_local=str(tmp_path / "job")))
    checkpointer.save(model, model.optimizer_dict, model.scheduler_dict, scaler, iteration=3)
    checkpoint = Path(checkpointer.save_dirname) / "iter_000000003"
    restored = _TinyTBSM(cfg)
    restored_scaler = torch.amp.GradScaler("cpu", init_scale=2.0, growth_interval=99)
    assert checkpointer.load(restored, restored.optimizer_dict, restored.scheduler_dict, restored_scaler) == 3
    _assert_same(_state(restored, restored_scaler), state)
    noise = torch.randn(2, 4, 2, 2, 2)
    expected_sample = restored.backward_simulation(None, None, noise.shape, with_grad=False, initial_noise=noise)[0]
    rng = torch.get_rng_state()
    expected = trainer.training_step(model, scaler, batch, iteration=3)
    torch.set_rng_state(rng)
    actual = trainer.training_step(restored, restored_scaler, batch, iteration=3)
    _assert_same(actual, expected)
    _assert_same(_state(restored, restored_scaler), _state(model, scaler))

    args = _sampler_args(tmp_path, combination)
    args.checkpoint = checkpoint
    sampler = importlib.import_module("scripts.sample_checkpoint")
    inference_cfg = sampler.prepare_config(args, [1, 2, 4])
    inference = _TinyTBSM(inference_cfg).eval()
    inference.on_train_start()
    loader = VideoCheckpointer(inference_cfg.checkpoint, SimpleNamespace(path_local=str(tmp_path / "sampling-job")))
    assert loader.load(inference) == 0
    assert not inference.matchers
    generated = inference.backward_simulation(None, None, noise.shape, with_grad=False, initial_noise=noise)[0]
    torch.testing.assert_close(generated, expected_sample, rtol=0, atol=0)
