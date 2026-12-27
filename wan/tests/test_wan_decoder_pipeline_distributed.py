"""Two-rank CUDA parity test for the native PyTorch Wan decoder pipeline.

Run in a CUDA environment with ``torchrun --standalone --nproc_per_node=2 -m unittest tests.test_wan_decoder_pipeline_distributed``.
"""

from __future__ import annotations

import copy
import os
import unittest

import torch
import torch.distributed as dist

from method.runtime.pipeline import TorchDecoderPipeline, TorchPipelineConfig
from method.runtime.decoder import (
    RecomputePipelineDecoderBackend,
    build_wan_recompute_pipeline_backend,
)
from method.backbones.vae import WanVAE_
from method.runtime.decoder.wan import WanDecoderGraph, take_wan_decoder_stage


def _make_vae(device: torch.device) -> WanVAE_:
    torch.manual_seed(7)
    return WanVAE_(
        dim=8,
        z_dim=4,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
    ).to(device).eval().requires_grad_(False)


@unittest.skipUnless("RANK" in os.environ, "requires torchrun")
class WanDecoderPipelineDistributedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        backend = os.environ.get("VIDEO_TEST_DIST_BACKEND", "nccl")
        dist.init_process_group(backend)
        cls.rank = dist.get_rank()
        if backend == "nccl":
            cls.device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(cls.device)
        else:
            cls.device = torch.device("cpu")

    @classmethod
    def tearDownClass(cls) -> None:
        dist.destroy_process_group()

    def test_two_stage_forward_and_input_gradient(self) -> None:
        self.assertEqual(dist.get_world_size(), 2)
        reference_vae = _make_vae(self.device)
        pipeline_vae = copy.deepcopy(reference_vae)

        torch.manual_seed(23)
        # Each microbatch contains multiple temporal frames. This exercises
        # stage-local cache reads/writes within a native PipelineStage step,
        # rather than only testing a stateless single-frame transfer.
        latent = torch.randn(2, 4, 3, 2, 2, device=self.device)
        reference_input = reference_vae.conv2(latent).detach().requires_grad_(True)
        reference_graph = WanDecoderGraph.partition(reference_vae.decoder, 2)
        reference_output, _ = reference_graph.forward_step(reference_input)
        reference_loss = reference_output.square().mean()
        reference_loss.backward()

        # Determine static microbatch shapes before releasing non-owned stages.
        shape_graph = WanDecoderGraph.partition(pipeline_vae.decoder, 2)
        sample = pipeline_vae.conv2(latent[:1]).detach()
        stage_inputs = []
        stage_outputs = []
        value = sample
        for stage in shape_graph.stages:
            stage_inputs.append(value)
            value, _ = stage.forward_step(value, stage.initial_state())
            stage_outputs.append(value)
        del shape_graph

        local_stage, _ = take_wan_decoder_stage(
            pipeline_vae,
            stage_id=self.rank,
            num_stages=2,
            group=dist.group.WORLD,
        )
        pipeline_input = pipeline_vae.conv2(latent).detach().requires_grad_(True)
        target = torch.zeros_like(reference_output)
        schedules = ("gpipe", "1f1b")
        requested_schedule = os.environ.get("VIDEO_TEST_PIPELINE_SCHEDULE")
        if requested_schedule:
            schedules = (requested_schedule,)
        for schedule_name in schedules:
            with self.subTest(schedule=schedule_name):
                runtime = TorchDecoderPipeline.from_stage(
                    local_stage,
                    stage_index=self.rank,
                    config=TorchPipelineConfig(
                        num_stages=2,
                        num_microbatches=2,
                        schedule=schedule_name,
                    ),
                    device=self.device,
                    group=dist.group.WORLD,
                    input_args=(stage_inputs[self.rank],),
                    output_args=(stage_outputs[self.rank],),
                )
                if (
                    schedule_name == "1f1b"
                    and dist.get_backend() == "gloo"
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "unsupported with the Gloo backend"
                    ):
                        runtime.schedule(
                            loss_fn=lambda output, target: (output - target).square().mean()
                            / 2
                        )
                    continue
                schedule = runtime.schedule(
                    loss_fn=lambda output, target: (output - target).square().mean() / 2
                )
                losses = []
                if self.rank == 0:
                    pipeline_input.grad = None
                    runtime.run(
                        schedule,
                        pipeline_input,
                        target=target,
                        losses=losses,
                    )
                else:
                    output = runtime.run(schedule, target=target, losses=losses)
                    torch.testing.assert_close(output, reference_output, rtol=2e-4, atol=2e-5)

                if self.rank == 0:
                    torch.testing.assert_close(
                        pipeline_input.grad,
                        reference_input.grad,
                        rtol=2e-4,
                        atol=2e-5,
                    )

    def test_recompute_backend_exposes_standard_autograd(self) -> None:
        self.assertEqual(dist.get_world_size(), 2)
        reference_vae = _make_vae(self.device)
        pipeline_vae = copy.deepcopy(reference_vae)
        torch.manual_seed(29)
        latent = torch.randn(2, 4, 3, 2, 2, device=self.device)
        value = reference_vae.conv2(latent).detach()
        reference_input = value.clone().requires_grad_(True)
        reference_graph = WanDecoderGraph.partition(reference_vae.decoder, 2)
        reference_output, _ = reference_graph.forward_step(reference_input)
        reference_output.square().mean().backward()

        shape_graph = WanDecoderGraph.partition(pipeline_vae.decoder, 2)
        stage_inputs = []
        stage_outputs = []
        sample = pipeline_vae.conv2(latent[:1]).detach()
        activation = sample
        for stage in shape_graph.stages:
            stage_inputs.append(activation)
            activation, _ = stage.forward_step(activation, stage.initial_state())
            stage_outputs.append(activation)
        del shape_graph
        local_stage, _ = take_wan_decoder_stage(
            pipeline_vae,
            stage_id=self.rank,
            num_stages=2,
            group=dist.group.WORLD,
        )

        schedules = ("gpipe", "1f1b")
        requested_schedule = os.environ.get("VIDEO_TEST_PIPELINE_SCHEDULE")
        if requested_schedule:
            schedules = (requested_schedule,)
        for schedule_name in schedules:
            with self.subTest(schedule=schedule_name):
                runtime = TorchDecoderPipeline.from_stage(
                    local_stage,
                    stage_index=self.rank,
                    config=TorchPipelineConfig(2, 2, schedule_name),
                    device=self.device,
                    group=dist.group.WORLD,
                    input_args=(stage_inputs[self.rank],),
                    output_args=(stage_outputs[self.rank],),
                )
                backend = RecomputePipelineDecoderBackend(runtime)
                actual_input = value.clone().requires_grad_(True)
                actual_output = backend.decode(actual_input, requires_grad=True)
                forward_error = (actual_output - reference_output).abs().max()
                dist.all_reduce(forward_error, op=dist.ReduceOp.MAX)
                self.assertLessEqual(float(forward_error), 2e-4)
                actual_output.square().mean().backward()
                gradient_error = (actual_input.grad - reference_input.grad).abs().max()
                dist.all_reduce(gradient_error, op=dist.ReduceOp.MAX)
                self.assertLessEqual(float(gradient_error), 2e-4)

    def test_builder_moves_only_stage_runtime(self) -> None:
        reference_vae = _make_vae(self.device)
        pipeline_vae = copy.deepcopy(reference_vae)
        latent = torch.randn(2, 4, 3, 2, 2, device=self.device)
        reference_latent = latent.detach().requires_grad_(True)
        reference_input = reference_vae.conv2(reference_latent)
        reference_graph = WanDecoderGraph.partition(reference_vae.decoder, 2)
        reference_output, _ = reference_graph.forward_step(reference_input)
        reference_output.square().mean().backward()
        reference_grad = reference_latent.grad.detach().clone()

        backend = build_wan_recompute_pipeline_backend(
            pipeline_vae,
            latent,
            num_stages=2,
            group=dist.group.WORLD,
            input_transform=pipeline_vae.conv2,
        )
        self.assertEqual(next(backend.stage_module.parameters()).device, self.device)
        if self.rank == 0:
            self.assertEqual(next(backend.input_transform_module.parameters()).device, self.device)
        actual_input = latent.detach().requires_grad_(True)
        actual = backend.decode(actual_input, requires_grad=True)
        torch.testing.assert_close(actual, reference_output, rtol=2e-4, atol=2e-5)
        actual.square().mean().backward()
        torch.testing.assert_close(actual_input.grad, reference_grad, rtol=2e-4, atol=2e-5)

    def test_temporal_streaming_builder_matches_forward_and_gradient(self) -> None:
        num_stages = dist.get_world_size()
        self.assertIn(num_stages, (2, 4))
        reference_vae = _make_vae(self.device)
        pipeline_vae = copy.deepcopy(reference_vae)
        torch.manual_seed(47)
        latent = torch.randn(2, 4, 5, 2, 2, device=self.device)
        reference_latent = latent.detach().requires_grad_(True)
        reference_input = reference_vae.conv2(reference_latent)
        reference_graph = WanDecoderGraph.partition(reference_vae.decoder, num_stages)
        reference_output, _ = reference_graph.forward_step(reference_input)
        reference_output.square().mean().backward()

        backend = build_wan_recompute_pipeline_backend(
            pipeline_vae,
            latent,
            num_stages=num_stages,
            group=dist.group.WORLD,
            input_transform=pipeline_vae.conv2,
            temporal_chunk_size=2,
        )
        self.assertEqual(len(backend.runtime.items), 6)
        actual_latent = latent.detach().requires_grad_(True)
        actual_output = backend.decode(actual_latent, requires_grad=True)
        torch.testing.assert_close(
            actual_output, reference_output, rtol=2e-4, atol=2e-5
        )
        actual_output.square().mean().backward()
        torch.testing.assert_close(
            actual_latent.grad, reference_latent.grad, rtol=2e-4, atol=2e-5
        )

    def test_owner_only_representor_matches_replicated_gradient(self) -> None:
        num_stages = dist.get_world_size()
        self.assertIn(num_stages, (2, 4))

        class MeanRepresentor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def extract_tokens(self, video, *, requires_grad):
                del requires_grad
                self.calls += 1
                return video.mean(dim=(-1, -2)).transpose(1, 2)

        reference_vae = _make_vae(self.device)
        pipeline_vae = copy.deepcopy(reference_vae)
        torch.manual_seed(53)
        latent = torch.randn(2, 4, 5, 2, 2, device=self.device)

        reference_latent = latent.detach().requires_grad_(True)
        reference_input = reference_vae.conv2(reference_latent)
        reference_graph = WanDecoderGraph.partition(reference_vae.decoder, num_stages)
        reference_video, _ = reference_graph.forward_step(reference_input)
        reference_tokens = (
            reference_video / 2 + 0.5
        ).clamp(0, 1).mean(dim=(-1, -2)).transpose(1, 2)
        mean_rank_weight = (num_stages + 1) / 2
        (reference_tokens.square().mean() * mean_rank_weight).backward()

        backend = build_wan_recompute_pipeline_backend(
            pipeline_vae,
            latent,
            num_stages=num_stages,
            group=dist.group.WORLD,
            input_transform=pipeline_vae.conv2,
            temporal_chunk_size=2,
        )
        representor = MeanRepresentor()
        actual_latent = latent.detach().requires_grad_(True)
        (actual_tokens,) = backend.represent(
            actual_latent,
            (representor,),
            requires_grad=True,
        )
        torch.testing.assert_close(
            actual_tokens, reference_tokens, rtol=2e-4, atol=2e-5
        )
        (actual_tokens.square().mean() * (self.rank + 1)).backward()
        torch.testing.assert_close(
            actual_latent.grad, reference_latent.grad, rtol=2e-4, atol=2e-5
        )
        expected_calls = int(self.rank == backend.output_owner_group_rank)
        self.assertEqual(representor.calls, expected_calls)

    def test_multiple_representors_run_on_distinct_pipeline_ranks(self) -> None:
        num_stages = dist.get_world_size()
        self.assertIn(num_stages, (2, 4))

        class MomentRepresentor(torch.nn.Module):
            def __init__(self, power: int):
                super().__init__()
                self.power = power
                self.calls = 0

            def extract_tokens(self, video, *, requires_grad):
                del requires_grad
                self.calls += 1
                return video.pow(self.power).mean(dim=(-1, -2)).transpose(1, 2)

        reference_vae = _make_vae(self.device)
        pipeline_vae = copy.deepcopy(reference_vae)
        torch.manual_seed(59)
        latent = torch.randn(2, 4, 5, 2, 2, device=self.device)

        reference_latent = latent.detach().requires_grad_(True)
        reference_input = reference_vae.conv2(reference_latent)
        reference_graph = WanDecoderGraph.partition(reference_vae.decoder, num_stages)
        reference_video, _ = reference_graph.forward_step(reference_input)
        normalized_video = (reference_video / 2 + 0.5).clamp(0, 1)
        reference_tokens = tuple(
            normalized_video.pow(power).mean(dim=(-1, -2)).transpose(1, 2)
            for power in (1, 2)
        )
        mean_rank_weight = (num_stages + 1) / 2
        reference_loss = (
            reference_tokens[0].square().mean()
            + 0.25 * reference_tokens[1].sin().mean()
        ) * mean_rank_weight
        reference_loss.backward()

        backend = build_wan_recompute_pipeline_backend(
            pipeline_vae,
            latent,
            num_stages=num_stages,
            group=dist.group.WORLD,
            input_transform=pipeline_vae.conv2,
            temporal_chunk_size=2,
        )
        representors = (MomentRepresentor(1), MomentRepresentor(2))
        actual_latent = latent.detach().requires_grad_(True)
        actual_tokens = backend.represent(
            actual_latent,
            representors,
            requires_grad=True,
        )
        for actual, expected in zip(actual_tokens, reference_tokens, strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        actual_loss = (
            actual_tokens[0].square().mean()
            + 0.25 * actual_tokens[1].sin().mean()
        ) * (self.rank + 1)
        actual_loss.backward()
        torch.testing.assert_close(
            actual_latent.grad, reference_latent.grad, rtol=2e-4, atol=2e-5
        )
        self.assertEqual(
            representors[0].calls,
            int(self.rank == backend._representation_worker_group_rank(0)),
        )
        self.assertEqual(
            representors[1].calls,
            int(self.rank == backend._representation_worker_group_rank(1)),
        )

    def test_single_frame_steady_state_matches_forward_and_gradient(self) -> None:
        num_stages = dist.get_world_size()
        self.assertIn(num_stages, (2, 4))
        reference_vae = _make_vae(self.device)
        pipeline_vae = copy.deepcopy(reference_vae)
        torch.manual_seed(53)
        latent = torch.randn(1, 4, 5, 2, 2, device=self.device)
        reference_latent = latent.detach().requires_grad_(True)
        reference_output, _ = WanDecoderGraph.partition(
            reference_vae.decoder, num_stages
        ).forward_step(reference_vae.conv2(reference_latent))
        reference_output.square().mean().backward()

        backend = build_wan_recompute_pipeline_backend(
            pipeline_vae,
            latent,
            num_stages=num_stages,
            group=dist.group.WORLD,
            input_transform=pipeline_vae.conv2,
            temporal_chunk_size=1,
        )
        self.assertEqual(
            [(item.temporal_start, item.temporal_end) for item in backend.runtime.items],
            [(0, 2), (2, 3), (3, 4), (4, 5)],
        )
        for _ in range(10):
            actual_latent = latent.detach().requires_grad_(True)
            actual_output = backend.decode(actual_latent, requires_grad=True)
            torch.testing.assert_close(
                actual_output, reference_output, rtol=2e-4, atol=2e-5
            )
            actual_output.square().mean().backward()
            torch.testing.assert_close(
                actual_latent.grad, reference_latent.grad, rtol=2e-4, atol=2e-5
            )

if __name__ == "__main__":
    unittest.main()
