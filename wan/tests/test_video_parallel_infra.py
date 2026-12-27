"""Tests for decoder pipeline and context-parallel primitives used by training."""

from __future__ import annotations

import copy
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

from method.models.representation_base import WanRepresentationModel, _validate_decoder_parallel_config
from method.runtime.pipeline import (
    TemporalStreamingDecoderPipeline,
    TorchDecoderPipeline,
    TorchPipelineConfig,
)
from method.backbones.vae import WanVAE_
from method.runtime.a2a_cp import _SeqAllToAllQKV, fused_qkv_a2a_communicate
from method.runtime.context_parallel import (
    broadcast as cp_broadcast,
)
from method.runtime.context_parallel import (
    broadcast_split_tensor,
    cat_outputs_cp,
    cat_outputs_cp_with_grad,
    split_inputs_cp,
)
from method.runtime.decoder import (
    LocalTokenizerDecoderBackend,
    RecomputePipelineDecoderBackend,
    WanDecoderInputTransform,
)
from method.runtime.decoder.backend import _representor_input
from method.runtime.decoder.wan import WanDecoderGraph, take_wan_decoder_stage


def _make_vae() -> WanVAE_:
    torch.manual_seed(7)
    return WanVAE_(
        dim=8,
        z_dim=4,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
    ).eval().requires_grad_(False)


class DecoderParallelConfigTest(unittest.TestCase):
    def test_contract(self) -> None:
        valid = SimpleNamespace(
            decoder_pipeline_stages=2,
            decoder_pipeline_temporal_chunk_size=0,
            decoder_pipeline_cuts=None,
            decoder_pipeline_input_shape=(2, 4, 3, 2, 2),
        )
        _validate_decoder_parallel_config(valid)
        for field, value in (
            ("decoder_pipeline_stages", True),
            ("decoder_pipeline_temporal_chunk_size", -1),
            ("decoder_pipeline_input_shape", (2, 4, 3, 2)),
        ):
            invalid = SimpleNamespace(**vars(valid))
            setattr(invalid, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                _validate_decoder_parallel_config(invalid)

    def test_full_cp_decoder_pipeline_uses_dedicated_process_group(self) -> None:
        model = WanRepresentationModel.__new__(WanRepresentationModel)
        model.config = SimpleNamespace(decoder_pipeline_stages=2)
        base_group = mock.sentinel.base_cp_group
        decoder_groups = {
            (0, 1): mock.sentinel.decoder_group_01,
            (2, 3): mock.sentinel.decoder_group_23,
        }
        created_groups = iter(
            (
                decoder_groups[(0, 1)],
                mock.sentinel.decoder_link_01,
                decoder_groups[(2, 3)],
                mock.sentinel.decoder_link_23,
            )
        )

        def all_gather_memberships(output, local_membership):
            self.assertEqual(local_membership, (0, 1))
            output[:] = [(0, 1), (0, 1), (2, 3), (2, 3)]

        with (
            mock.patch(
                "method.models.representation_base.parallel_state",
                SimpleNamespace(
                    is_initialized=lambda: True,
                    get_context_parallel_group=lambda: base_group,
                ),
            ),
            mock.patch(
                "method.models.representation_base.dist.get_world_size",
                side_effect=lambda group=None: 2 if group is base_group else 4,
            ),
            mock.patch(
                "method.models.representation_base.dist.get_process_group_ranks",
                return_value=(0, 1),
            ),
            mock.patch("method.models.representation_base.dist.get_rank", return_value=0),
            mock.patch(
                "method.models.representation_base.dist.all_gather_object",
                side_effect=all_gather_memberships,
            ),
            mock.patch(
                "method.models.representation_base.dist.new_group",
                side_effect=lambda *, ranks, timeout=None: next(created_groups),
            ) as new_group,
        ):
            actual = model._decoder_pipeline_group()

        self.assertIs(actual, decoder_groups[(0, 1)])
        self.assertIsNot(actual, base_group)
        self.assertEqual(
            [call.kwargs["ranks"] for call in new_group.call_args_list],
            [[0, 1], [0, 1], [2, 3], [2, 3]],
        )
        self.assertEqual(
            model._decoder_pipeline_link_subgroups[(0, 1)],
            (mock.sentinel.decoder_link_01,),
        )


class WanContextParallelCommunicationTest(unittest.TestCase):
    def test_qkv_uses_one_all_to_all_collective(self) -> None:
        collective = mock.Mock(
            side_effect=lambda output, input, **kwargs: (
                output.copy_(input),
                None,
            )[1]
        )
        cases = (
            (True, (1, 4, 4, 2), (1, 8, 2, 2)),
            (False, (1, 8, 2, 2), (1, 4, 4, 2)),
        )
        for local_seq_2_local_head, input_shape, output_shape in cases:
            with self.subTest(local_seq_2_local_head=local_seq_2_local_head):
                collective.reset_mock()
                inputs = [torch.randn(input_shape) for _ in range(3)]
                with mock.patch(
                    "method.runtime.a2a_cp.dist.all_to_all_single", collective
                ):
                    outputs = fused_qkv_a2a_communicate(
                        inputs,
                        cp_size=2,
                        cp_group=mock.sentinel.cp_group,
                        local_seq_2_local_head=local_seq_2_local_head,
                    )

                collective.assert_called_once()
                self.assertNotIn("async_op", collective.call_args.kwargs)
                self.assertEqual(
                    [tuple(output.shape) for output in outputs],
                    [output_shape] * 3,
                )

    @unittest.skipUnless(
        int(os.environ.get("WORLD_SIZE", "1")) > 1 and torch.cuda.is_available(),
        "requires a multi-GPU torchrun",
    )
    def test_fused_qkv_forward_backward_is_finite(self) -> None:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        owns_process_group = not dist.is_initialized()
        if owns_process_group:
            dist.init_process_group("nccl")
            self.addCleanup(dist.destroy_process_group)
        world_size = dist.get_world_size()
        generator = torch.Generator(device="cuda").manual_seed(1234 + local_rank)
        values = tuple(
            torch.randn(
                1,
                32,
                2 * world_size,
                16,
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
                requires_grad=True,
            )
            for _ in range(3)
        )

        outputs = _SeqAllToAllQKV.apply(
            dist.group.WORLD,
            *values,
            world_size,
            True,
        )
        sum(output.float().square().mean() for output in outputs).backward()

        for tensor in (*outputs, *(value.grad for value in values)):
            self.assertIsNotNone(tensor)
            self.assertTrue(torch.isfinite(tensor).all())
        dist.barrier()


class TemporalPipelineP2PTest(unittest.TestCase):
    class _Work:
        def __init__(self, *, completed: bool) -> None:
            self.completed = completed
            self.wait_count = 0

        def wait(self) -> None:
            self.wait_count += 1
            self.completed = True

    def test_runtime_preserves_global_input_dtype_contract(self) -> None:
        with (
            mock.patch.object(dist, "get_world_size", return_value=1),
            mock.patch.object(dist, "get_rank", return_value=0),
        ):
            runtime = TemporalStreamingDecoderPipeline(
                torch.nn.Identity(),
                stage_index=0,
                num_stages=1,
                group=mock.Mock(),
                device=torch.device("cpu"),
                items=(mock.Mock(),),
                item_input_specs=(((1,), torch.bfloat16),),
                item_output_specs=(((1,), torch.bfloat16),),
                global_input_shape=(1,),
                global_input_dtype=torch.bfloat16,
                global_output_shape=(1,),
            )

        self.assertEqual(runtime.global_input_dtype, torch.bfloat16)

    def test_finish_send_waits_for_the_single_request(self) -> None:
        work = self._Work(completed=False)
        TemporalStreamingDecoderPipeline._finish_send((work, torch.empty(0)))
        self.assertEqual(work.wait_count, 1)
        TemporalStreamingDecoderPipeline._finish_send(None)

    def test_p2p_uses_the_adjacent_link_process_group(self) -> None:
        runtime = object.__new__(TemporalStreamingDecoderPipeline)
        runtime.stage_index = 1
        runtime.group = "pipeline"
        runtime.p2p_link_groups = ("link01", "link12", "link23")
        runtime.device = torch.device("cpu")
        runtime._p2p_stream = None

        with (
            mock.patch.object(dist, "isend", return_value=self._Work(completed=True)) as isend,
            mock.patch.object(dist, "irecv", return_value=self._Work(completed=True)) as irecv,
        ):
            runtime._isend(torch.empty(1), dst=2, tag=7)
            runtime._post_recv((1,), torch.float32, src=0, tag=8)

        isend.assert_called_once_with(
            mock.ANY, group_dst=1, group="link12", tag=7
        )
        irecv.assert_called_once_with(
            mock.ANY, group_src=0, group="link01", tag=8
        )

    def test_p2p_send_maps_upper_to_lower_endpoint(self) -> None:
        runtime = object.__new__(TemporalStreamingDecoderPipeline)
        runtime.stage_index = 2
        runtime.group = "pipeline"
        runtime.p2p_link_groups = ("link01", "link12", "link23")
        runtime.device = torch.device("cpu")
        runtime._p2p_stream = None

        with mock.patch.object(
            dist, "isend", return_value=self._Work(completed=True)
        ) as isend:
            runtime._isend(torch.empty(1), dst=1, tag=9)

        isend.assert_called_once_with(
            mock.ANY, group_dst=0, group="link12", tag=9
        )

    def test_stage_failure_aborts_all_p2p_communicators(self) -> None:
        runtime = object.__new__(TemporalStreamingDecoderPipeline)
        runtime.group = mock.Mock()
        runtime.p2p_link_groups = (mock.Mock(), mock.Mock())
        runtime.stage = mock.Mock()
        runtime.stage.forward_step.side_effect = RuntimeError("stage failed")

        with self.assertRaisesRegex(RuntimeError, "stage failed"):
            runtime._forward_step(torch.empty(1), object())

        runtime.group.abort.assert_called_once_with()
        for group in runtime.p2p_link_groups:
            group.abort.assert_called_once_with()

    def test_forward_queues_send_before_next_receive(self) -> None:
        runtime = object.__new__(TemporalStreamingDecoderPipeline)
        runtime.stage_index = 1
        runtime.num_stages = 3
        runtime.items = (
            SimpleNamespace(batch_index=0, temporal_start=0, temporal_end=1),
            SimpleNamespace(batch_index=0, temporal_start=1, temporal_end=2),
        )
        runtime.global_input_shape = (1, 1, 2)
        runtime.item_input_specs = (
            ((1,), torch.float32),
            ((1,), torch.float32),
        )
        runtime.stage = mock.Mock()
        runtime.stage.initial_state.return_value = object()
        events = []

        def post_recv(_shape, _dtype, _src, tag):
            events.append(("recv", tag))
            return torch.ones(1), self._Work(completed=True)

        def isend(value, _dst, tag):
            events.append(("send", tag))
            return self._Work(completed=True)

        runtime._post_recv = post_recv
        runtime._finish_recv = lambda value, _work: value
        runtime._forward_step = lambda value, state: (value, state)
        runtime._isend = isend
        runtime._require_send_work = lambda work: work
        runtime._synchronize_p2p_stream = lambda: None

        self.assertIsNone(runtime.run_forward(None))
        self.assertLess(events.index(("send", 0)), events.index(("recv", 1)))


class LocalDecoderBackendTest(unittest.TestCase):
    class _Tokenizer:
        def __init__(self) -> None:
            self.calls = []

        def decode(self, value):
            self.calls.append("inference")
            return value * 2

        def decode_differentiable(self, value):
            self.calls.append("differentiable")
            return value * 3

    def test_selects_decode_path_from_effective_grad_mode(self) -> None:
        tokenizer = self._Tokenizer()
        backend = LocalTokenizerDecoderBackend(tokenizer)
        value = torch.ones(1, requires_grad=True)
        actual = backend.decode(value, requires_grad=True)
        actual.sum().backward()
        torch.testing.assert_close(value.grad, torch.full_like(value, 3))
        with torch.no_grad():
            backend.decode(value, requires_grad=True)
        backend.decode(value, requires_grad=False)
        self.assertEqual(
            tokenizer.calls,
            ["differentiable", "inference", "inference"],
        )
        self.assertTrue(backend.supports_higher_order_latent_gradients)

    def test_rejects_invalid_tokenizer_and_backend(self) -> None:
        with self.assertRaises(TypeError):
            LocalTokenizerDecoderBackend(object())

    def test_module_backend_participates_in_lifecycle_but_not_training_state(self) -> None:
        class ModuleBackend(torch.nn.Module):
            supports_higher_order_latent_gradients = True

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(()))

            def decode(self, latents, *, requires_grad):
                return latents * self.weight

        backend = ModuleBackend()
        model = WanRepresentationModel.__new__(WanRepresentationModel)
        torch.nn.Module.__init__(model)
        model.set_decoder_backend(backend)
        self.assertIs(model._decoder_backend, backend)
        self.assertIs(model._decoder_runtime_module, backend)
        self.assertFalse(
            any(key.startswith("_decoder_runtime_module") for key in model.state_dict())
        )
        model.load_state_dict({}, strict=True)

    def test_pipeline_backend_registers_module_input_transform(self) -> None:
        backend = object.__new__(RecomputePipelineDecoderBackend)
        torch.nn.Module.__init__(backend)
        transform = torch.nn.Linear(2, 2, bias=False).eval().requires_grad_(False)
        backend.add_module("input_transform_module", transform)
        object.__setattr__(backend, "input_transform", transform)
        self.assertIs(backend.input_transform_module, transform)
        self.assertIn("input_transform_module.weight", backend.state_dict())

    def test_wan_input_transform_applies_latent_denormalization(self) -> None:
        conv = torch.nn.Conv3d(2, 3, kernel_size=1, bias=False)
        shift = torch.tensor([1.0, -2.0])
        inverse_std = torch.tensor([0.5, 2.0])
        transform = WanDecoderInputTransform(conv, (shift, inverse_std))
        value = torch.randn(1, 2, 2, 3, 3)
        expected = conv(
            value / inverse_std.view(1, 2, 1, 1, 1)
            + shift.view(1, 2, 1, 1, 1)
        )
        torch.testing.assert_close(transform(value), expected)

    def test_wan_input_transform_matches_vae_compute_dtype(self) -> None:
        conv = torch.nn.Conv3d(2, 3, kernel_size=1).to(torch.bfloat16)
        transform = WanDecoderInputTransform(
            conv,
            (
                torch.zeros(2, dtype=torch.bfloat16),
                torch.ones(2, dtype=torch.bfloat16),
            ),
        )
        value = torch.randn(1, 2, 2, 3, 3, dtype=torch.float32)
        output = transform(value)
        self.assertEqual(output.dtype, torch.bfloat16)

    def test_representor_input_matches_frozen_parameter_dtype(self) -> None:
        representor = torch.nn.Conv3d(3, 4, kernel_size=1).float().requires_grad_(False)
        video = torch.randn(
            1, 3, 2, 4, 4, dtype=torch.bfloat16, requires_grad=True
        )
        aligned = _representor_input(video, representor)
        self.assertEqual(aligned.dtype, torch.float32)
        representor(aligned).sum().backward()
        self.assertIsNotNone(video.grad)
        self.assertEqual(video.grad.dtype, torch.bfloat16)

    def test_model_rejects_backend_without_required_higher_order_capability(self) -> None:
        class FirstOrderBackend:
            supports_higher_order_latent_gradients = False

            def decode(self, latents, *, requires_grad):
                del requires_grad
                return latents

        model = WanRepresentationModel.__new__(WanRepresentationModel)
        torch.nn.Module.__init__(model)
        model.set_decoder_backend(FirstOrderBackend())
        with self.assertRaisesRegex(ValueError, "higher-order latent gradients"):
            model.require_decoder_higher_order_latent_gradients()


class WanDecoderPartitionTest(unittest.TestCase):
    def test_partition_rejects_boolean_and_noninteger_boundaries(self) -> None:
        vae = _make_vae()
        with self.assertRaisesRegex(ValueError, "num_stages must be an integer"):
            WanDecoderGraph.partition(vae.decoder, True)
        with self.assertRaisesRegex(ValueError, "cuts must contain integers"):
            WanDecoderGraph.partition(vae.decoder, 2, cuts=(1.5,))

    def test_decoder_rejects_invalid_activation_and_state(self) -> None:
        vae = _make_vae()
        graph = WanDecoderGraph.partition(vae.decoder, 1)
        with self.assertRaisesRegex(ValueError, "5D"):
            graph.forward_step(torch.zeros(1, 4, 2, 2))
        with self.assertRaisesRegex(ValueError, "at least one"):
            graph.forward_step(torch.zeros(1, 4, 0, 2, 2))
        with self.assertRaises(TypeError):
            graph.stages[0].forward_step(
                torch.zeros(1, 4, 1, 2, 2), state="invalid"
            )

    def test_first_frame_matches_original_decoder(self) -> None:
        reference = _make_vae()
        partitioned = copy.deepcopy(reference)
        latent = torch.randn(1, 4, 1, 2, 2)
        expected = reference.decode(latent, [0.0, 1.0])
        graph = WanDecoderGraph.partition(partitioned.decoder, num_stages=2)
        actual, _ = graph.forward_step(partitioned.conv2(latent))
        torch.testing.assert_close(actual, expected)

    def test_partition_matches_decoder_and_latent_gradient(self) -> None:
        reference = _make_vae()
        partitioned = copy.deepcopy(reference)
        graph = WanDecoderGraph.partition(partitioned.decoder, num_stages=3)

        latent_reference = torch.randn(1, 4, 5, 2, 2, requires_grad=True)
        latent_partitioned = latent_reference.detach().clone().requires_grad_(True)
        expected = reference.decode(latent_reference, [0.0, 1.0])

        activation = partitioned.conv2(latent_partitioned)
        state = graph.initial_state()
        outputs = []
        for frame in activation.split(1, dim=2):
            output, state = graph.forward_step(frame, state)
            outputs.append(output)
        actual = torch.cat(outputs, dim=2)

        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        expected.square().mean().backward()
        torch.testing.assert_close(
            latent_partitioned.grad,
            latent_reference.grad,
            rtol=2e-4,
            atol=2e-5,
        )
        self.assertEqual(len(graph.manifest), 3)
        self.assertEqual(
            sum(item.cache_slots for item in graph.manifest),
            sum(len(stage_state.slots) for stage_state in state),
        )
        names = tuple(
            name for partition in graph.manifest for name in partition.logical_names
        )
        self.assertEqual(names[0], "conv1")
        self.assertTrue(names[-1].startswith("head."))

    def test_take_stage_releases_non_owned_decoder_parameters(self) -> None:
        vae = _make_vae()
        full_decoder_parameters = sum(p.numel() for p in vae.decoder.parameters())
        stage, manifest = take_wan_decoder_stage(
            vae, stage_id=1, num_stages=3
        )
        self.assertIsInstance(vae.decoder, torch.nn.Identity)
        self.assertLess(sum(p.numel() for p in stage.parameters()), full_decoder_parameters)
        self.assertEqual(stage.partition, manifest[1])
        logical_keys = stage.logical_state_dict()
        self.assertTrue(logical_keys)
        self.assertTrue(all(key.startswith("decoder.") for key in logical_keys))
        clone, _ = take_wan_decoder_stage(_make_vae(), stage_id=1, num_stages=3)
        clone.load_logical_state_dict(logical_keys)
        for key, value in clone.logical_state_dict().items():
            torch.testing.assert_close(value, logical_keys[key])

    def test_take_stage_rejects_boolean_and_noninteger_parameters(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be integers"):
            take_wan_decoder_stage(_make_vae(), stage_id=0, num_stages=True)
        with self.assertRaisesRegex(ValueError, "must be integers"):
            take_wan_decoder_stage(_make_vae(), stage_id=0.0, num_stages=1)

    def test_logical_state_loads_across_partition_degrees(self) -> None:
        source_vae = _make_vae()
        source_graph = WanDecoderGraph.partition(source_vae.decoder, num_stages=2)
        canonical = {
            key: value.detach().clone()
            for key, value in source_graph.logical_state_dict().items()
        }
        layer_count = len(WanDecoderGraph._flatten(source_vae.decoder))
        for stages in (1, 3, 4, layer_count):
            with self.subTest(stages=stages):
                target_vae = _make_vae()
                for parameter in target_vae.decoder.parameters():
                    parameter.data.zero_()
                target_graph = WanDecoderGraph.partition(
                    target_vae.decoder, num_stages=stages
                )
                target_graph.load_logical_state_dict(canonical)
                loaded = target_graph.logical_state_dict()
                self.assertEqual(set(loaded), set(canonical))
                for key, value in loaded.items():
                    torch.testing.assert_close(value, canonical[key])


@unittest.skipUnless(int(os.environ.get("WORLD_SIZE", "0")) == 1, "requires 1 rank")
class SingleRankPipelineDistributedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dist.init_process_group("gloo")

    @classmethod
    def tearDownClass(cls) -> None:
        dist.destroy_process_group()

    def test_single_stage_schedules_match_reference(self) -> None:
        vae = _make_vae()
        graph = WanDecoderGraph.partition(vae.decoder, num_stages=1)
        torch.manual_seed(41)
        value = vae.conv2(torch.randn(2, 4, 3, 2, 2)).detach()
        reference_input = value.clone().requires_grad_(True)
        reference, _ = graph.forward_step(reference_input)
        reference.square().mean().backward()
        sample_output, _ = graph.forward_step(value[:1])
        target = torch.zeros_like(reference)
        for schedule_name in ("gpipe", "1f1b"):
            with self.subTest(schedule=schedule_name):
                pipeline_input = value.clone().requires_grad_(True)
                runtime = TorchDecoderPipeline.from_stage(
                    graph.stages[0],
                    stage_index=0,
                    config=TorchPipelineConfig(
                        num_stages=1,
                        num_microbatches=2,
                        schedule=schedule_name,
                    ),
                    device=torch.device("cpu"),
                    group=dist.group.WORLD,
                    input_args=(value[:1],),
                    output_args=(sample_output,),
                )
                output = runtime.run(
                    runtime.schedule(
                        loss_fn=lambda predicted, expected: (
                            predicted - expected
                        ).square().mean()
                        / 2
                    ),
                    pipeline_input,
                    target=target,
                    losses=[],
                )
                torch.testing.assert_close(output, reference, rtol=2e-4, atol=2e-5)
                torch.testing.assert_close(
                    pipeline_input.grad,
                    reference_input.grad,
                    rtol=2e-4,
                    atol=2e-5,
                )

    def test_recompute_backend_matches_plain_autograd(self) -> None:
        vae = _make_vae()
        graph = WanDecoderGraph.partition(vae.decoder, num_stages=1)
        value = vae.conv2(torch.randn(2, 4, 3, 2, 2)).detach()
        reference_input = value.clone().requires_grad_(True)
        reference, _ = graph.forward_step(reference_input)
        reference.square().mean().backward()
        sample_output, _ = graph.forward_step(value[:1])

        for schedule_name in ("gpipe", "1f1b"):
            with self.subTest(schedule=schedule_name):
                runtime = TorchDecoderPipeline.from_stage(
                    graph.stages[0],
                    stage_index=0,
                    config=TorchPipelineConfig(
                        num_stages=1,
                        num_microbatches=2,
                        schedule=schedule_name,
                    ),
                    device=torch.device("cpu"),
                    group=dist.group.WORLD,
                    input_args=(value[:1],),
                    output_args=(sample_output,),
                )
                backend = RecomputePipelineDecoderBackend(runtime)
                actual_input = value.clone().requires_grad_(True)
                actual = backend.decode(actual_input, requires_grad=True)
                actual.square().mean().backward()
                torch.testing.assert_close(actual, reference, rtol=2e-4, atol=2e-5)
                torch.testing.assert_close(
                    actual_input.grad,
                    reference_input.grad,
                    rtol=2e-4,
                    atol=2e-5,
                )

    def test_recompute_backend_supports_sequential_gradient_accumulation(self) -> None:
        vae = _make_vae()
        graph = WanDecoderGraph.partition(vae.decoder, num_stages=1)
        value = vae.conv2(torch.randn(2, 4, 3, 2, 2)).detach()
        sample_output, _ = graph.forward_step(value[:1])
        runtime = TorchDecoderPipeline.from_stage(
            graph.stages[0],
            stage_index=0,
            config=TorchPipelineConfig(1, 2),
            device=torch.device("cpu"),
            group=dist.group.WORLD,
            input_args=(value[:1],),
            output_args=(sample_output,),
        )
        backend = RecomputePipelineDecoderBackend(runtime)

        actual_input = value.clone().requires_grad_(True)
        for scale in (1.0, 0.5):
            backend.decode(actual_input, requires_grad=True).square().mean().mul(scale).backward()

        reference_input = value.clone().requires_grad_(True)
        for scale in (1.0, 0.5):
            reference, _ = graph.forward_step(reference_input)
            reference.square().mean().mul(scale).backward()
        torch.testing.assert_close(
            actual_input.grad,
            reference_input.grad,
            rtol=2e-4,
            atol=2e-5,
        )

    def test_recompute_backend_supports_retained_graph_backward(self) -> None:
        vae = _make_vae()
        graph = WanDecoderGraph.partition(vae.decoder, num_stages=1)
        value = vae.conv2(torch.randn(2, 4, 3, 2, 2)).detach()
        sample_output, _ = graph.forward_step(value[:1])
        runtime = TorchDecoderPipeline.from_stage(
            graph.stages[0], stage_index=0,
            config=TorchPipelineConfig(1, 2), device=torch.device("cpu"),
            group=dist.group.WORLD, input_args=(value[:1],),
            output_args=(sample_output,),
        )
        backend = RecomputePipelineDecoderBackend(runtime)
        self.assertFalse(backend.supports_higher_order_latent_gradients)
        actual_input = value.clone().requires_grad_(True)
        output = backend.decode(actual_input, requires_grad=True)
        output.square().mean().backward(retain_graph=True)
        output.square().mean().mul(0.5).backward()

        reference_input = value.clone().requires_grad_(True)
        reference, _ = graph.forward_step(reference_input)
        reference.square().mean().backward(retain_graph=True)
        reference.square().mean().mul(0.5).backward()
        torch.testing.assert_close(
            actual_input.grad, reference_input.grad, rtol=2e-4, atol=2e-5
        )

    def test_recompute_backend_rejects_higher_order_latent_gradient(self) -> None:
        vae = _make_vae()
        graph = WanDecoderGraph.partition(vae.decoder, num_stages=1)
        value = vae.conv2(torch.randn(2, 4, 3, 2, 2)).detach()
        sample_output, _ = graph.forward_step(value[:1])
        runtime = TorchDecoderPipeline.from_stage(
            graph.stages[0], stage_index=0,
            config=TorchPipelineConfig(1, 2), device=torch.device("cpu"),
            group=dist.group.WORLD, input_args=(value[:1],),
            output_args=(sample_output,),
        )
        backend = RecomputePipelineDecoderBackend(runtime)
        actual_input = value.clone().requires_grad_(True)
        output = backend.decode(actual_input, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "higher-order"):
            torch.autograd.grad(output.square().mean(), actual_input, create_graph=True)

    def test_recompute_backend_inference_path_does_not_build_graph(self) -> None:
        vae = _make_vae()
        graph = WanDecoderGraph.partition(vae.decoder, num_stages=1)
        value = vae.conv2(torch.randn(2, 4, 3, 2, 2)).detach().requires_grad_(True)
        sample_output, _ = graph.forward_step(value[:1].detach())
        runtime = TorchDecoderPipeline.from_stage(
            graph.stages[0],
            stage_index=0,
            config=TorchPipelineConfig(1, 2),
            device=torch.device("cpu"),
            group=dist.group.WORLD,
            input_args=(value[:1].detach(),),
            output_args=(sample_output,),
        )
        backend = RecomputePipelineDecoderBackend(runtime)
        output = backend.decode(value, requires_grad=False)
        self.assertFalse(output.requires_grad)

    def test_recompute_backend_collectively_rejects_bad_input_transform(self) -> None:
        vae = _make_vae()
        graph = WanDecoderGraph.partition(vae.decoder, num_stages=1)
        value = vae.conv2(torch.randn(2, 4, 3, 2, 2)).detach()
        sample_output, _ = graph.forward_step(value[:1])
        runtime = TorchDecoderPipeline.from_stage(
            graph.stages[0],
            stage_index=0,
            config=TorchPipelineConfig(1, 2),
            device=torch.device("cpu"),
            group=dist.group.WORLD,
            input_args=(value[:1],),
            output_args=(sample_output,),
        )
        backend = RecomputePipelineDecoderBackend(
            runtime, input_transform=lambda tensor: tensor[..., :-1]
        )
        with self.assertRaisesRegex(ValueError, "input_transform returned shape"):
            backend.decode(value, requires_grad=False)

    def test_recompute_backend_collectively_reports_transform_exception(self) -> None:
        vae = _make_vae()
        graph = WanDecoderGraph.partition(vae.decoder, num_stages=1)
        value = vae.conv2(torch.randn(2, 4, 3, 2, 2)).detach()
        sample_output, _ = graph.forward_step(value[:1])
        runtime = TorchDecoderPipeline.from_stage(
            graph.stages[0], stage_index=0,
            config=TorchPipelineConfig(1, 2), device=torch.device("cpu"),
            group=dist.group.WORLD, input_args=(value[:1],),
            output_args=(sample_output,),
        )
        def broken(_):
            raise RuntimeError("transform boom")
        backend = RecomputePipelineDecoderBackend(runtime, input_transform=broken)
        with self.assertRaisesRegex(ValueError, "transform boom"):
            backend.decode(value, requires_grad=False)


@unittest.skipUnless(int(os.environ.get("WORLD_SIZE", "0")) == 2, "requires 2 ranks")
class ContextParallelCpuDistributedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dist.init_process_group("gloo")

    @classmethod
    def tearDownClass(cls) -> None:
        dist.destroy_process_group()

    def test_split_and_autograd_safe_concat_preserve_cpu_device(self) -> None:
        rank = dist.get_rank()
        value = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        local = split_inputs_cp(value, seq_dim=-1, cp_group=dist.group.WORLD)
        expected = value[..., rank * 2 : (rank + 1) * 2]
        self.assertEqual(local.device.type, "cpu")
        torch.testing.assert_close(local, expected)

        local_with_grad = local.detach().requires_grad_(True)
        gathered = cat_outputs_cp_with_grad(
            local_with_grad, seq_dim=-1, cp_group=dist.group.WORLD
        )
        torch.testing.assert_close(gathered, value)
        gathered.square().sum().backward()
        torch.testing.assert_close(local_with_grad.grad, 2 * expected)

        plain = cat_outputs_cp(local, seq_dim=-1, cp_group=dist.group.WORLD)
        torch.testing.assert_close(plain, value)

    def test_broadcast_preserves_cpu_device(self) -> None:
        rank = dist.get_rank()
        value = torch.tensor([3.0, 5.0]) if rank == 0 else torch.empty(2)
        result = cp_broadcast(value, dist.group.WORLD)
        self.assertEqual(result.device.type, "cpu")
        torch.testing.assert_close(result, torch.tensor([3.0, 5.0]))

    def test_static_metadata_broadcast_fast_path(self) -> None:
        value = torch.tensor([7.0, 9.0]) if dist.get_rank() == 0 else torch.zeros(2)
        result = cp_broadcast(
            value,
            dist.group.WORLD,
            assume_same_tensor_metadata=True,
            tensor_contract="test.static.vector",
        )
        torch.testing.assert_close(result, torch.tensor([7.0, 9.0]))

        matrix = (
            torch.arange(6, dtype=torch.float32).reshape(2, 3)
            if dist.get_rank() == 0
            else torch.zeros(2, 3)
        )
        matrix = cp_broadcast(
            matrix,
            dist.group.WORLD,
            assume_same_tensor_metadata=True,
            tensor_contract="test.static.matrix",
        )
        torch.testing.assert_close(
            matrix, torch.arange(6, dtype=torch.float32).reshape(2, 3)
        )

        # Reusing a contract with stable metadata skips setup validation but
        # still broadcasts the current tensor contents.
        value = torch.tensor([11.0, 13.0]) if dist.get_rank() == 0 else torch.zeros(2)
        result = cp_broadcast(
            value,
            dist.group.WORLD,
            assume_same_tensor_metadata=True,
            tensor_contract="test.static.vector",
        )
        torch.testing.assert_close(result, torch.tensor([11.0, 13.0]))

    def test_static_broadcast_requires_contract(self) -> None:
        with self.assertRaisesRegex(ValueError, "tensor_contract"):
            cp_broadcast(
                torch.zeros(2),
                dist.group.WORLD,
                assume_same_tensor_metadata=True,
            )

    def test_broadcast_resizes_different_rank_placeholder(self) -> None:
        value = (
            torch.arange(6, dtype=torch.float32).reshape(2, 3)
            if dist.get_rank() == 0
            else torch.empty(1)
        )
        result = cp_broadcast(value, dist.group.WORLD)
        self.assertEqual(tuple(result.shape), (2, 3))
        torch.testing.assert_close(
            result, torch.arange(6, dtype=torch.float32).reshape(2, 3)
        )

    def test_broadcast_resizes_dtype_mismatch_placeholder(self) -> None:
        value = (
            torch.arange(4, dtype=torch.float32)
            if dist.get_rank() == 0
            else torch.empty(1, dtype=torch.int64)
        )
        result = cp_broadcast(value, dist.group.WORLD)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, torch.arange(4, dtype=torch.float32))

    def test_broadcast_split_preserves_cpu_and_selects_local_shard(self) -> None:
        rank = dist.get_rank()
        value = (
            torch.arange(8, dtype=torch.float32).reshape(2, 4)
            if rank == 0
            else torch.empty(1, dtype=torch.int64)
        )
        local = broadcast_split_tensor(value, 1, dist.group.WORLD)
        expected = torch.arange(8, dtype=torch.float32).reshape(2, 4).chunk(2, dim=1)[rank]
        self.assertEqual(local.device.type, "cpu")
        self.assertEqual(local.dtype, torch.float32)
        torch.testing.assert_close(local, expected)


if __name__ == "__main__":
    unittest.main()
