"""Decoder subgroups must receive a complete external-feature generator VJP."""

from datetime import timedelta
import importlib
import json
import math
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
import torch.nn.functional as F

from method.configs.builders.nextgan_video import make_combination_config
from method.models.nextgan import GANVideoModel, _GeneratorState, _token_shard
from method.runtime.context_parallel import cat_outputs_cp_with_grad
from method.runtime.decoder import RecomputePipelineDecoderBackend
from method.runtime.pipeline import TorchDecoderPipeline, TorchPipelineConfig
from scripts.preflight import verify_training_recipe


COMBINATIONS = ("internvideo_next_dinov3", "dinov3_vjepa2_videomaev2")
SAMPLERS = ("sample_checkpoint", "sample_gan_checkpoint", "generate_vbench")


@pytest.mark.parametrize("combination", COMBINATIONS)
@pytest.mark.parametrize("size", ("1p3b", "14b"))
def test_nextgan_video_trackers_stay_inside_each_decoder_copy(combination, size):
    cfg = make_combination_config(size=size, combination=combination)
    assert cfg.model_parallel.context_parallel_size == 8
    assert cfg.model.config.fsdp_shard_size == 8
    assert cfg.model.config.decoder_pipeline_stages == 4
    assert cfg.model.config.tracker_context_parallel_size == 4
    verify_training_recipe(cfg, world_size=24)


@pytest.mark.parametrize("combination", COMBINATIONS)
@pytest.mark.parametrize("tracker_cp", (None, 8))
def test_preflight_rejects_tracker_tokens_split_between_decoder_copies(combination, tracker_cp):
    cfg = make_combination_config(combination=combination)
    cfg.model.config.tracker_context_parallel_size = tracker_cp
    with pytest.raises(ValueError, match="decoder subgroup receives all token gradients"):
        verify_training_recipe(cfg, world_size=24)


@pytest.mark.parametrize("sampler_name", SAMPLERS)
@pytest.mark.parametrize("cp", (8, 4, 1))
@pytest.mark.parametrize("combination", (*COMBINATIONS, "latent_dit"))
def test_checkpoint_sampling_adapts_video_tracker_groups_only(sampler_name, cp, combination, tmp_path):
    args = SimpleNamespace(
        config_module=f"method.configs.experiments.nextgan.wan21_1p3b_{combination}",
        config_file=None, checkpoint=tmp_path / "checkpoint", num_frames=81,
        context_parallel_size=cp, fsdp_shard_size=cp, guidance_scale=1.0,
        unconditional_embedding_path=None, strict_checkpoint=False,
        retain_matchers=False, sigma_max=None, steps=4,
    )
    sampler = importlib.import_module("scripts." + sampler_name)
    cfg = (
        sampler.prepare_config(args)[0] if sampler_name == "generate_vbench"
        else sampler.prepare_config(args, [1, 2, 4])
    )
    verify_training_recipe(cfg, world_size=cp)
    latent = combination == "latent_dit"
    assert cfg.model.config.tracker_context_parallel_size == (cp if latent else min(cp, 4))
    assert cfg.model.config.decoder_pipeline_stages == (1 if latent or cp == 1 else 4)


class _DenseDecoderStage(nn.Module):
    """Mix every latent position, so missing token VJPs cannot cancel locally."""

    def __init__(self, index):
        super().__init__()
        generator = torch.Generator().manual_seed(240 + index)
        self.weight = nn.Parameter(torch.randn(8, 8, generator=generator) * 0.1, requires_grad=False)

    def initial_state(self):
        return None

    def forward_step(self, value, state):
        return (value.flatten(1) @ self.weight.T).reshape_as(value).clone(), None


class _VideoRepresentor(nn.Module):
    input_domain = "video"

    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def extract_tokens(self, video, *, requires_grad):
        value = video.flatten(2).transpose(1, 2)
        return torch.cat(tuple(value.pow(power) for power in range(1, self.dimension + 1)), dim=-1)


class _TokenPotential(nn.Module):
    """An additive tracker isolates the decoder VJP from attention numerics."""

    energy_reduction = "sum"

    def __init__(self, dimension, group):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(1, dimension + 1, dtype=torch.float32))
        self.group = group

    def forward(self, tokens):
        cp = 1 if self.group is None else dist.get_world_size(self.group)
        return (tokens * self.weight).sum(dim=(1, 2)) * cp


class _Field(nn.Module):
    loss_weight = 1.0

    def __init__(self, dimension, group):
        super().__init__()
        self.representor = _VideoRepresentor(dimension)
        self.tracker = _TokenPotential(dimension, group)

    def normalize(self, tokens):
        return F.normalize(tokens.float(), dim=-1) * math.sqrt(tokens.shape[-1])

    def energy(self, tokens, text, time, text_mask, *, token_grid_shape):
        return self.tracker(tokens)


def _generator(fields, group):
    model = GANVideoModel.__new__(GANVideoModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(loss_mode="nextgan")
    model.discriminators = nn.ModuleList(fields)
    model._tracker_context_parallel_group = MethodType(lambda self: group, model)
    return model


def _generator_loss(model, features):
    tokens = tuple(field.normalize(value) for field, value in zip(model.discriminators, features, strict=True))
    state = _GeneratorState(
        graph_fake_tokens=tokens, tracker_time=torch.zeros(1),
        text_embeddings=torch.zeros(1, 1, 1), text_mask=None,
        token_grids=((1, 1, 8),) * len(tokens),
    )
    return model._compute_generator_step(state)[1]


def _distributed_video_generator(rank, output, scenarios):
    torch.set_num_threads(1)
    output = Path(output)
    dist.init_process_group(
        "gloo", rank=rank, world_size=4,
        init_method=(output / "rendezvous").as_uri(), timeout=timedelta(seconds=40),
    )
    records = []
    try:
        groups = [dist.new_group(ranks=[0, 1]), dist.new_group(ranks=[2, 3])]
        decoder_group = groups[rank // 2]
        shape = torch.zeros(1, 1, 1, 1, 8)
        runtime = TorchDecoderPipeline.from_stage(
            _DenseDecoderStage(rank % 2), stage_index=rank % 2,
            config=TorchPipelineConfig(num_stages=2, num_microbatches=1, schedule="gpipe"),
            device=torch.device("cpu"), group=decoder_group,
            input_args=(shape,), output_args=(shape,),
        )
        initial = torch.linspace(-1, 1, 8).reshape_as(shape)
        for combination, field_count, tracker_cp in scenarios:
            backend = RecomputePipelineDecoderBackend(
                runtime, gradient_reduction="mean", completion_group=decoder_group,
            )
            # Shrink the public Wan CP8 / PP4 layout by two without changing
            # the tracker-to-decoder ratio. The old tracker CP8 selects WORLD
            # here and fails the input and upstream-parameter parity checks.
            group = decoder_group if tracker_cp == 2 else dist.group.WORLD
            fields = tuple(_Field(index + 2, group) for index in range(field_count))
            model = _generator(fields, group)
            local = initial.chunk(4, dim=-1)[rank].clone().requires_grad_(True)
            scale = torch.tensor(1.0, requires_grad=True)
            full = cat_outputs_cp_with_grad(local * scale, seq_dim=4, cp_group=dist.group.WORLD)
            features = backend.represent(full, tuple(field.representor for field in fields), requires_grad=True)
            local_features = tuple(_token_shard(value, tracker_cp, dist.get_rank(group)) for value in features)
            actual_loss = _generator_loss(model, local_features)
            actual_loss.backward()

            reference_fields = tuple(_Field(index + 2, None) for index in range(field_count))
            reference = _generator(reference_fields, None)
            reference_input = initial.clone().requires_grad_(True)
            reference_scale = torch.tensor(1.0, requires_grad=True)
            value = reference_input * reference_scale
            for index in range(2):
                value = _DenseDecoderStage(index).forward_step(value, None)[0]
            video = (value / 2 + 0.5).clamp(0, 1)
            reference_features = tuple(field.representor.extract_tokens(video, requires_grad=True) for field in reference_fields)
            reference_loss = _generator_loss(reference, reference_features)
            reference_loss.backward()

            expected = reference_input.grad.chunk(4, dim=-1)[rank]
            torch.testing.assert_close(local.grad, expected, rtol=2e-5, atol=2e-7)
            merged_parameter_gradient = scale.grad.detach().clone()
            dist.all_reduce(merged_parameter_gradient)
            torch.testing.assert_close(merged_parameter_gradient, reference_scale.grad, rtol=2e-5, atol=2e-7)
            mean_loss = actual_loss.detach().clone()
            dist.all_reduce(mean_loss)
            torch.testing.assert_close(mean_loss / 4, reference_loss.detach(), rtol=2e-5, atol=2e-7)
            assert all(parameter.grad is None for parameter in model.parameters())
            assert all(parameter.grad is None for parameter in backend.parameters())
            records.append({
                "combination": combination, "field_count": field_count,
                "tracker_cp": tracker_cp,
                "input_gradient_error": float((local.grad - expected).abs().max()),
                "merged_parameter_gradient_error": float((merged_parameter_gradient - reference_scale.grad).abs()),
            })
            dist.monitored_barrier(timeout=timedelta(seconds=5))
    finally:
        (output / f"rank{rank}.json").write_text(json.dumps(records, indent=2))
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_public_nextgan_video_layout_preserves_input_and_merged_generator_gradients(tmp_path):
    scenarios = []
    for combination in COMBINATIONS:
        cfg = make_combination_config(combination=combination)
        scenarios.append((
            combination, len(cfg.model.config.discriminators),
            cfg.model.config.tracker_context_parallel_size // 2,
        ))
    mp.spawn(_distributed_video_generator, args=(str(tmp_path), scenarios), nprocs=4, join=True)
    for rank in range(4):
        records = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert [record["field_count"] for record in records] == [2, 3]
        assert all(record["input_gradient_error"] < 2e-7 for record in records)
        assert all(record["merged_parameter_gradient_error"] < 2e-7 for record in records)
