"""Current noisy latent recipes must remain constructible at sampling entry points."""

import copy
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from test_nextgan2_checkpoint_chain import single_rank_dcp as single_rank_dcp

from method.checkpointing.distributed import VideoCheckpointer
from method.models.tbsm import TBSMVideoModel
from method.models.representation_base import _validate_decoder_parallel_config
from method.models.representation_base import WanRepresentationModel
from method.models.nextgan2 import NextGAN2VideoModel
from scripts.preflight import (
    prepare_checkpoint_inference,
    verify_training_recipe,
)

ENTRIES = ("sample_gan_checkpoint", "sample_checkpoint", "generate_vbench")
FEATURE = "experiments.nextgan2.wan21_1p3b"
GAN = "experiments.logistic.wan21_1p3b_latent_dit"


def args_for(tmp_path, module):
    return SimpleNamespace(
        config_module="method.configs." + module,
        config_file=None,
        checkpoint=tmp_path / "iter_000001000",
        num_frames=81,
        context_parallel_size=4,
        fsdp_shard_size=4,
        guidance_scale=1.0,
        unconditional_embedding_path=None,
        strict_checkpoint=False,
        retain_matchers=False,
        sigma_max=None,
        steps=4,
    )


def prepare(entry, args):
    module = importlib.import_module("scripts." + entry)
    if entry == "generate_vbench":
        return module.prepare_config(args)[0]
    return module.prepare_config(args, [1, 2, 4])


@pytest.mark.parametrize("entry", ENTRIES)
def test_sampler_clears_training_load_exclusions_and_updates_tracker_cp(
    entry, monkeypatch, tmp_path
):
    recipe = importlib.import_module("method.configs." + GAN)
    cfg = recipe.make_config()
    cfg.checkpoint.keys_not_to_resume = ["model"]
    cfg.checkpoint.only_load_scheduler_state = True
    cfg.freeze()
    monkeypatch.setattr(recipe, "make_config", lambda: copy.deepcopy(cfg))
    args = args_for(tmp_path, GAN)
    result = prepare(entry, args)
    assert (
        result.model.config.tracker_context_parallel_size == args.context_parallel_size
    )
    checkpointer = VideoCheckpointer(result.checkpoint, result.job)
    keys, path = checkpointer.keys_to_resume_during_load()
    assert keys == {"model"} and path == str(args.checkpoint)
    assert not result.checkpoint.only_load_scheduler_state
    assert not result.checkpoint.load_training_state


@pytest.mark.parametrize("entry", ENTRIES)
def test_streaming_sampler_fallback_clears_pipeline_only_options(entry, tmp_path):
    args = args_for(tmp_path, "builders.logistic_streaming")
    args.context_parallel_size = args.fsdp_shard_size = 1
    cfg = prepare(entry, args)
    assert cfg.model.config.decoder_pipeline_stages == 1
    assert cfg.model.config.decoder_pipeline_temporal_chunk_size == 0
    assert cfg.model.config.decoder_pipeline_cuts is None
    assert cfg.model.config.decoder_pipeline_input_shape is None
    _validate_decoder_parallel_config(cfg.model.config)


@pytest.mark.parametrize("entry", ENTRIES)
def test_all_current_latent_recipes_prepare_for_model_only_sampling(
    entry, monkeypatch, tmp_path
):
    roots = Path(__file__).resolve().parents[1] / "method/configs"
    paths = sorted({
        *(roots / "builders" / f"{name}.py" for name in (
            "logistic", "logistic_streaming", "nextgan_video", "nextgan_latent", "nextgan2", "tbsm",
        )),
        *(p for method in ("logistic", "nextgan", "nextgan2", "tbsm")
          for p in (roots / "experiments" / method).glob("wan21_*.py")),
    })
    checked = []
    for path in paths:
        name = ".".join(path.relative_to(roots).with_suffix("").parts)
        recipe = importlib.import_module("method.configs." + name)
        original = recipe.make_config()
        fields = original.model.config.get(
            "discriminators", original.model.config.get("matchers", [])
        )
        if not any(field["representor"]["type"] == "latent_dit" for field in fields):
            continue
        args = args_for(tmp_path, name)
        cfg = prepare(entry, args)
        verify_training_recipe(cfg, world_size=8)
        checkpointer = VideoCheckpointer(cfg.checkpoint, cfg.job)
        keys, checkpoint_path = checkpointer.keys_to_resume_during_load()
        assert keys == {"model"} and checkpoint_path == str(args.checkpoint), path.stem
        assert cfg.checkpoint.strict_resume, path.stem
        assert cfg.model.config.net == original.model.config.net, path.stem
        checked.append(name)
    assert len(checked) == 10


@pytest.mark.parametrize("invalid", ["removed_noise_option", "decoder_pipeline"])
def test_gan_sampler_cannot_repair_excluded_nextgan2_layout(
    invalid, monkeypatch, tmp_path
):
    recipe_name = "experiments.nextgan2.wan21_1p3b"
    recipe = importlib.import_module("method.configs." + recipe_name)
    cfg = recipe.make_config()
    if invalid == "removed_noise_option":
        cfg.model.config.matchers[0]["representor"]["noise_timestep_range"] = [0, 1000]
    else:
        cfg.model.config.decoder_pipeline_stages = 3
    monkeypatch.setattr(recipe, "make_config", lambda: cfg)
    with pytest.raises(ValueError):
        prepare("sample_gan_checkpoint", args_for(tmp_path, recipe_name))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "recipe_name", [GAN, FEATURE, "experiments.tbsm.wan21_1p3b_latent_dit"]
)
def test_all_latent_sampling_requires_exact_checkpoint_shapes(
    entry, recipe_name, monkeypatch, tmp_path
):
    recipe = importlib.import_module("method.configs." + recipe_name)
    cfg = recipe.make_config()
    cfg.checkpoint.dcp_allow_mismatched_size = True
    monkeypatch.setattr(recipe, "make_config", lambda: cfg)
    with pytest.raises(ValueError, match="exact checkpoint tensor sizes"):
        prepare(entry, args_for(tmp_path, recipe_name))


@pytest.mark.parametrize(
    "recipe_name", [GAN, FEATURE, "experiments.tbsm.wan21_1p3b_latent_dit"]
)
@pytest.mark.parametrize("invalid", ["world", "zero_cp", "zero_shard", "ulysses"])
def test_non_nextgan2_training_rejects_invalid_parallel_layout(recipe_name, invalid):
    cfg = importlib.import_module("method.configs." + recipe_name).make_config()
    world = 32
    if invalid == "world":
        world = 3
    elif invalid == "zero_cp":
        cfg.model_parallel.context_parallel_size = 0
    elif invalid == "zero_shard":
        cfg.model.config.fsdp_shard_size = 0
    else:
        cfg.model_parallel.context_parallel_size = 8
        cfg.model.config.net.context_parallel_backend = "ulysses"
    with pytest.raises(ValueError):
        verify_training_recipe(cfg, world_size=world)


@pytest.mark.parametrize("tracker_cp", [0, 3])
def test_training_rejects_invalid_tracker_topology(tracker_cp):
    cfg = importlib.import_module("method.configs." + GAN).make_config()
    cfg.model.config.tracker_context_parallel_size = tracker_cp
    with pytest.raises(ValueError, match="tracker CP|tracker_context_parallel_size"):
        verify_training_recipe(cfg, world_size=32)


def test_wider_tracker_cp_remains_supported():
    cfg = importlib.import_module("method.configs." + GAN).make_config()
    cfg.model.config.tracker_context_parallel_size = 16
    verify_training_recipe(cfg, world_size=32)


# Reuse the real single-rank DCP transport used by the NextGAN2 restore tests.


def tiny_nextgan2_lora_model():
    from test_nextgan2_video import TinyNextGAN2
    from method.objectives.parameter_ema import TrainableParameterEMA
    from method.backbones.lora import LoRAConfig, inject_lora

    model = TinyNextGAN2()
    model.net = nn.Module()
    model.net.proj = nn.Linear(4, 4)
    inject_lora(model.net, LoRAConfig(enabled=True, rank=2, alpha=2, targets=("proj",)))
    model.generator_ema = TrainableParameterEMA(model.net)
    return model


@pytest.mark.parametrize("missing", [None, "lora", "ema_shadow", "ema_updates"])
def test_latent_model_only_dcp_load_requires_lora_and_ema(
    single_rank_dcp, tmp_path, monkeypatch, missing
):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.api import CheckpointException
    from method.checkpointing.dcp import ModelWrapper
    from method.objectives.parameter_ema import TrainableParameterEMA

    torch.manual_seed(615)
    source = tiny_nextgan2_lora_model()
    with torch.no_grad():
        source.net.proj.lora_A.fill_(0.4)
        source.net.proj.lora_B.fill_(0.7)
    source.generator_ema.update(source.net)
    state = ModelWrapper(source).state_dict()
    if missing == "lora":
        del state["net.proj.lora_B"]
    elif missing == "ema_shadow":
        del state["generator_ema." + TrainableParameterEMA._key("proj.lora_B")]
    elif missing == "ema_updates":
        del state["generator_ema.updates"]
    args = args_for(tmp_path, FEATURE)
    dcp.save(state, checkpoint_id=args.checkpoint / "model")
    cfg = prepare("sample_checkpoint", args)
    checkpointer = VideoCheckpointer(
        cfg.checkpoint, SimpleNamespace(path_local=str(tmp_path / "unused-job"))
    )
    inference = tiny_nextgan2_lora_model()
    # NextGAN2 inference retains its field statistics and native EMA state.
    inference.eval()
    if missing is not None:
        with pytest.raises(CheckpointException, match="Missing key"):
            checkpointer.load(inference)
        return
    assert checkpointer.load(inference) == 0
    for name, value in inference.state_dict().items():
        torch.testing.assert_close(value, source.state_dict()[name], rtol=0, atol=0)
    assert inference.generator_ema.updates.item() == 1

    def sample_backbone(self, *args, **kwargs):
        return self.net.proj(kwargs["initial_noise"]), []

    monkeypatch.setattr(WanRepresentationModel, "backward_simulation", sample_backbone)
    noise = torch.randn(2, 4)
    raw = {
        name: value.detach().clone()
        for name, value in inference.net.state_dict().items()
    }
    generated, _ = NextGAN2VideoModel.backward_simulation(
        inference,
        with_grad=False,
        initial_noise=noise,
    )
    ema = source.generator_ema
    a = getattr(ema, TrainableParameterEMA._key("proj.lora_A"))
    b = getattr(ema, TrainableParameterEMA._key("proj.lora_B"))
    expected = source.net.proj.base(noise) + (noise @ a.T) @ b.T
    torch.testing.assert_close(generated, expected)
    for name, value in inference.net.state_dict().items():
        torch.testing.assert_close(value, raw[name], rtol=0, atol=0)


def test_plain_tbsm_repeated_inference_preparation_preserves_strict_loading(tmp_path):
    cfg = importlib.import_module(
        "method.configs.experiments.tbsm.wan21_1p3b_latent_dit"
    ).make_config()
    prepare_checkpoint_inference(cfg, tmp_path / "first", num_frames=81)
    assert not cfg.model.config.matchers and cfg.checkpoint.strict_resume
    prepare_checkpoint_inference(cfg, tmp_path / "second", num_frames=81)
    assert cfg.checkpoint.strict_resume
    cfg.checkpoint.dcp_allow_mismatched_size = True
    with pytest.raises(ValueError, match="exact checkpoint tensor sizes"):
        prepare_checkpoint_inference(cfg, tmp_path / "third", num_frames=81)


@pytest.mark.parametrize("entry", ENTRIES)
def test_too_many_inference_steps_fail_before_parallel_setup(
    entry, monkeypatch, tmp_path
):
    module = importlib.import_module("scripts." + entry)
    args = args_for(tmp_path, "experiments.nextgan2.wan21_1p3b")
    args.steps = 30 if entry == "generate_vbench" else [30]
    args.num_samples = 1
    args.limit = None
    args.group_index, args.group_count = 0, 1
    args.prompt, args.prompt_file, args.prompt_json = "test", None, None
    monkeypatch.setattr(module, "parse_args", lambda: args)
    init = (
        "_initialize_parallel"
        if entry == "generate_vbench"
        else "initialize_parallel"
    )

    def unexpected_init(*_args):
        raise AssertionError("invalid schedule reached distributed setup")

    monkeypatch.setattr(module, init, unexpected_init)
    with pytest.raises(ValueError, match="intermediate points|steps must be in"):
        module.main()


@pytest.mark.parametrize(
    "invalid",
    ["nan_sigma", "zero_sigma", "nondecreasing", "nan_middle", "negative_middle"],
)
def test_invalid_native_inference_schedule_is_rejected(invalid):
    from scripts.preflight import prepare_inference_steps

    cfg = importlib.import_module("method.configs." + GAN).make_config()
    if invalid == "nan_sigma":
        cfg.model.config.rcm_sigma_max = float("nan")
    elif invalid == "zero_sigma":
        cfg.model.config.rcm_sigma_max = 0.0
    else:
        cfg.model.config.rcm_mid_timesteps = {
            "nondecreasing": [1.0, 1.3, 0.6],
            "nan_middle": [1.3, float("nan"), 0.6],
            "negative_middle": [1.3, 1.0, -0.1],
        }[invalid]
    with pytest.raises(ValueError, match="Inference"):
        prepare_inference_steps(cfg, 4)


def test_explicit_long_inference_grid_remains_supported():
    from scripts.preflight import prepare_inference_steps

    cfg = importlib.import_module("method.configs." + GAN).make_config()
    cfg.model.config.rcm_mid_timesteps = [1.4, 1.2, 1.0, 0.8, 0.6, 0.4, 0.2]
    prepare_inference_steps(cfg, 8)
    model = TBSMVideoModel.__new__(TBSMVideoModel)
    nn.Module.__init__(model)
    model.config = cfg.model.config
    trajectory = model._build_backward_time_trajectory(1, 8, device=torch.device("cpu"))
    assert len(trajectory) == 9
    assert all(bool((a > b).all()) for a, b in zip(trajectory, trajectory[1:]))


def test_vbench_manifest_binds_the_actual_native_time_grid(tmp_path):
    from scripts.preflight import inference_metadata
    from scripts.vbench_generation_manifest import prepare_manifest

    cfg = importlib.import_module("method.configs." + GAN).make_config()
    model = nn.Identity()
    metadata = inference_metadata(cfg, model)
    assert metadata["weight_selection"] == "raw"
    assert metadata["rcm_mid_timesteps"] == [1.3, 1.0, 0.6]
    plan = dict(
        metadata,
        config=GAN,
        checkpoint="/closed/checkpoint",
        nfe=4,
        group_count=1,
        status="planned",
        videos=[],
    )
    prepare_manifest(tmp_path, plan)
    previous = (tmp_path / "manifest.json").read_bytes()
    cfg.model.config.rcm_mid_timesteps = [1.4, 1.0, 0.6]
    changed = dict(plan, **inference_metadata(cfg, model))
    with pytest.raises(ValueError, match="parameters differ"):
        prepare_manifest(tmp_path, changed)
    assert (tmp_path / "manifest.json").read_bytes() == previous
    ema_model = tiny_nextgan2_lora_model()
    assert inference_metadata(cfg, ema_model)["weight_selection"] == "ema"


def test_native_schedule_defaults_need_no_legacy_config_fields():
    from omegaconf import open_dict
    from scripts.preflight import inference_metadata, prepare_inference_steps

    cfg = importlib.import_module("method.configs." + GAN).make_config()
    with open_dict(cfg.model.config):
        del cfg.model.config.rcm_sigma_max
        del cfg.model.config.rcm_mid_timesteps
    prepare_inference_steps(cfg, 4)
    metadata = inference_metadata(cfg, nn.Identity())
    assert metadata["sigma_max"] == 80.0
    assert metadata["rcm_mid_timesteps"] == [1.3, 1.0, 0.6]
    model = TBSMVideoModel.__new__(TBSMVideoModel)
    nn.Module.__init__(model)
    model.config = cfg.model.config
    trajectory = model._build_backward_time_trajectory(1, 4, device=torch.device("cpu"))
    assert len(trajectory) == 5
