from __future__ import annotations

import os
import copy
import unittest
from contextlib import nullcontext
from unittest import mock

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.device_mesh import init_device_mesh

from method.objectives.tracker import (
    TextConditionedEnergyTracker,
    _freeze_spectral_norm_updates,
)
from method.models.nextgan import (
    GANVideoModel,
    _freeze_parameters,
    _gradient_buckets,
)
from method.runtime.dtensor_helper import broadcast_unsharded_model_states


class _Mesh:
    mesh_dim_names = ("replicate", "shard")
    ndim = 2

    @staticmethod
    def get_group(mesh_dim):
        return mesh_dim


class _DiscriminatorWithTracker(nn.Module):
    def __init__(self, tracker: nn.Module) -> None:
        super().__init__()
        self.tracker = tracker


class TrackerStateSyncTest(unittest.TestCase):
    @staticmethod
    def _model_with_tracker(tracker: nn.Module) -> GANVideoModel:
        model = GANVideoModel.__new__(GANVideoModel)
        nn.Module.__init__(model)
        model._pending_tracker_reductions = []
        model._tracker_grad_buffer_pool = {}
        model.discriminators = nn.ModuleList(
            [_DiscriminatorWithTracker(tracker)]
        )
        tracker._replicated_grad_parameters = tuple(tracker.parameters())
        return model

    def test_gradient_buckets_coalesce_by_size_dtype_and_device(self) -> None:
        gradients = [
            torch.empty(8, dtype=torch.float32),
            torch.empty(8, dtype=torch.float32),
            torch.empty(1, dtype=torch.float64),
            torch.empty(8, dtype=torch.float32),
        ]

        buckets = _gradient_buckets(gradients, bucket_limit=64)

        self.assertEqual([len(bucket) for bucket in buckets], [2, 1, 1])
        self.assertTrue(
            all(len({tensor.dtype for tensor in bucket}) == 1 for bucket in buckets)
        )

    def _compare_gradient_copy_paths(self, rank=0):
        tracker = nn.ParameterList([
            nn.Parameter(torch.ones(2, 3)),
            nn.Parameter(torch.ones(4, dtype=torch.bfloat16)),
            nn.Parameter(torch.ones((), dtype=torch.float64)),
            nn.Parameter(torch.ones(2, 2)),
        ])

        def scalar_copy(destinations, sources):
            for destination, source in zip(destinations, sources):
                destination.copy_(source)

        results = []
        for batched in (False, True):
            current = copy.deepcopy(tracker)
            model = self._model_with_tracker(current)
            optimizer = torch.optim.AdamW(current.parameters(), lr=0.01)
            snapshots = []
            copy_context = nullcontext() if batched else mock.patch(
                "method.models.nextgan.torch._foreach_copy_", side_effect=scalar_copy
            )
            with copy_context, mock.patch("method.models.nextgan._TRACKER_GRAD_BUCKET_BYTES", 32):
                for step in range(2):
                    for index, parameter in enumerate(current):
                        if index == 1 and rank == 1:
                            parameter.grad = None
                            continue
                        value = torch.arange(parameter.numel(), dtype=parameter.dtype)
                        value = value + rank + step / 8
                        parameter.grad = (
                            value.reshape(3, 2).t() if index == 0
                            else value.reshape(parameter.shape)
                        )
                    assert not current[0].grad.is_contiguous()
                    rng_state = torch.random.get_rng_state().clone()
                    model.on_after_backward(optimizer_key="discriminator")
                    model.wait_for_pending_tracker_reductions()
                    torch.testing.assert_close(torch.random.get_rng_state(), rng_state, rtol=0, atol=0)
                    assert not current[0].grad.is_contiguous()
                    snapshots.append([p.grad.clone() for p in current])
                    optimizer.step()
                    snapshots.append([p.detach().clone() for p in current])
                    optimizer.zero_grad(set_to_none=True)
            results.append((snapshots, copy.deepcopy(optimizer.state_dict())))
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)

    def test_batched_copies_match_scalar_copies_for_mixed_strided_gradients(self):
        def double(flat, **kwargs):
            flat.mul_(2)

        with (
            mock.patch("method.models.nextgan.dist.is_initialized", return_value=True),
            mock.patch("method.models.nextgan.dist.get_world_size", return_value=2),
            mock.patch("method.models.nextgan.dist.all_reduce", side_effect=double),
            mock.patch("method.models.representation_base.WanRepresentationModel.on_after_backward"),
        ):
            self._compare_gradient_copy_paths(rank=1)

    @unittest.skipUnless(
        int(os.environ.get("WORLD_SIZE", "1")) > 1,
        "requires a multi-process torchrun",
    )
    def test_distributed_batched_copies_preserve_gradients_and_optimizer_updates(self):
        owns_group = not dist.is_initialized()
        if owns_group:
            dist.init_process_group("gloo")
            self.addCleanup(dist.destroy_process_group)
        self._compare_gradient_copy_paths(rank=dist.get_rank())
        dist.barrier()

    def test_bucketed_reduction_averages_gradients_with_one_call_per_bucket(
        self,
    ) -> None:
        first = nn.Linear(4, 4, bias=False)
        second = nn.Linear(4, 4, bias=False)
        for parameter in (*first.parameters(), *second.parameters()):
            parameter.grad = torch.full_like(parameter, 3.0)
        model = GANVideoModel.__new__(GANVideoModel)
        nn.Module.__init__(model)
        model._pending_tracker_reductions = []
        model._tracker_grad_buffer_pool = {}
        model.discriminators = nn.ModuleList(
            [
                _DiscriminatorWithTracker(first),
                _DiscriminatorWithTracker(second),
            ]
        )
        for discriminator in model.discriminators:
            discriminator.tracker._replicated_grad_parameters = tuple(
                discriminator.tracker.parameters()
            )
        barrier_group = object()
        object.__setattr__(
            model, "_tracker_grad_sync_barrier_group", barrier_group
        )

        def sum_two_replicas(flat, **kwargs):
            del kwargs
            flat.mul_(2)

        with (
            mock.patch("method.models.nextgan.dist.is_initialized", return_value=True),
            mock.patch("method.models.nextgan.dist.get_world_size", return_value=2),
            mock.patch("method.models.nextgan._TRACKER_GRAD_BUCKET_BYTES", 96),
            mock.patch(
                "method.models.nextgan.dist.all_reduce",
                side_effect=sum_two_replicas,
            ) as all_reduce,
            mock.patch("method.models.nextgan.dist.barrier") as barrier,
            mock.patch("method.models.representation_base.WanRepresentationModel.on_after_backward"),
        ):
            model.on_after_backward()

        barrier.assert_called_once_with(group=barrier_group)
        self.assertEqual(all_reduce.call_count, 2)
        for discriminator in model.discriminators:
            for parameter in discriminator.tracker.parameters():
                torch.testing.assert_close(
                    parameter.grad, torch.full_like(parameter, 3.0)
                )

    def test_replicated_gan_tracker_broadcasts_parameters_and_buffers(self) -> None:
        tracker = nn.Linear(3, 2)
        tracker.register_buffer("spectral_state", torch.ones(2))

        with (
            mock.patch("method.models.nextgan.dist.is_initialized", return_value=True),
            mock.patch("method.models.nextgan.dist.get_world_size", return_value=2),
            mock.patch("method.models.nextgan.dist.broadcast") as broadcast,
        ):
            GANVideoModel._synchronize_replicated_tracker_state(tracker)

        state_tensors = (*tracker.parameters(), *tracker.buffers())
        self.assertEqual(broadcast.call_count, len(state_tensors))
        self.assertEqual(
            [call.args[0] for call in broadcast.call_args_list],
            list(state_tensors),
        )
        self.assertTrue(
            all(call.kwargs["src"] == 0 for call in broadcast.call_args_list)
        )

    def test_generator_backward_skips_replicated_tracker_sync(self) -> None:
        tracker = nn.Linear(4, 4, bias=False)
        model = self._model_with_tracker(tracker)

        with (
            mock.patch("method.models.nextgan.dist.is_initialized", return_value=True),
            mock.patch("method.models.nextgan.dist.get_world_size", return_value=2),
            mock.patch("method.models.nextgan.dist.all_reduce") as all_reduce,
            mock.patch("method.models.nextgan.dist.barrier") as barrier,
            mock.patch("method.models.representation_base.WanRepresentationModel.on_after_backward"),
        ):
            model.on_after_backward(optimizer_key="net")

        barrier.assert_not_called()
        all_reduce.assert_not_called()
        self.assertIsNone(tracker.weight.grad)

    def test_accumulation_microstep_skips_replicated_tracker_sync(self) -> None:
        tracker = nn.Linear(4, 4, bias=False)
        tracker.weight.grad = torch.ones_like(tracker.weight)
        model = self._model_with_tracker(tracker)

        with (
            mock.patch("method.models.nextgan.dist.is_initialized", return_value=True),
            mock.patch("method.models.nextgan.dist.get_world_size", return_value=2),
            mock.patch("method.models.nextgan.dist.all_reduce") as all_reduce,
            mock.patch("method.models.nextgan.dist.barrier") as barrier,
            mock.patch("method.models.representation_base.WanRepresentationModel.on_after_backward"),
        ):
            model.on_after_backward(
                optimizer_key="discriminator", sync_gradients=False
            )

        barrier.assert_not_called()
        all_reduce.assert_not_called()

    def test_flat_buffer_is_reused_only_after_async_work_completes(self) -> None:
        tracker = nn.Linear(4, 4, bias=False)
        tracker.weight.grad = torch.ones_like(tracker.weight)
        model = self._model_with_tracker(tracker)
        works = [mock.Mock(), mock.Mock(), mock.Mock()]

        with (
            mock.patch("method.models.nextgan.dist.is_initialized", return_value=True),
            mock.patch("method.models.nextgan.dist.get_world_size", return_value=2),
            mock.patch(
                "method.models.nextgan.dist.all_reduce", side_effect=works
            ) as all_reduce,
            mock.patch("method.models.representation_base.WanRepresentationModel.on_after_backward"),
        ):
            model.on_after_backward(optimizer_key="discriminator")
            first_buffer = all_reduce.call_args.args[0]
            model.on_after_backward(optimizer_key="discriminator")
            second_buffer = all_reduce.call_args.args[0]
            self.assertIsNot(first_buffer, second_buffer)

            model.wait_for_pending_tracker_reductions()
            tracker.weight.grad.fill_(1)
            model.on_after_backward(optimizer_key="discriminator")
            reused_buffer = all_reduce.call_args.args[0]

        self.assertTrue(
            any(reused_buffer is candidate for candidate in (first_buffer, second_buffer))
        )
        works[0].wait.assert_called_once_with()
        works[1].wait.assert_called_once_with()

    def test_parameters_and_buffers_are_broadcast_across_each_mesh_dimension(
        self,
    ) -> None:
        tracker = nn.Linear(3, 2)
        tracker.register_buffer("spectral_state", torch.ones(2))

        with (
            mock.patch(
                "method.runtime.dtensor_helper.dist.get_process_group_ranks",
                return_value=[0, 1],
            ),
            mock.patch("method.runtime.dtensor_helper.dist.broadcast") as broadcast,
        ):
            broadcast_unsharded_model_states(tracker, _Mesh())

        state_tensor_count = sum(1 for _ in tracker.parameters()) + sum(
            1 for _ in tracker.buffers()
        )
        self.assertEqual(broadcast.call_count, 2 * state_tensor_count)
        self.assertEqual(
            [call.kwargs["group"] for call in broadcast.call_args_list],
            ["replicate"] * state_tensor_count
            + ["shard"] * state_tensor_count,
        )

    @unittest.skipUnless(
        int(os.environ.get("WORLD_SIZE", "1")) > 1,
        "requires a multi-process torchrun",
    )
    def test_distributed_tracker_states_are_synchronized(self) -> None:
        owns_process_group = not dist.is_initialized()
        if owns_process_group:
            dist.init_process_group("gloo")
            self.addCleanup(dist.destroy_process_group)
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        replica_count = 2 if world_size >= 4 and world_size % 2 == 0 else 1
        tracker = nn.Linear(3, 2)
        tracker.register_buffer("spectral_state", torch.empty(2))
        with torch.no_grad():
            for tensor in (*tracker.parameters(), *tracker.buffers()):
                tensor.fill_(float(rank + 1))

        mesh = init_device_mesh(
            "cpu",
            (replica_count, world_size // replica_count),
            mesh_dim_names=("replicate", "shard"),
        )
        broadcast_unsharded_model_states(tracker, mesh)

        for tensor in (*tracker.parameters(), *tracker.buffers()):
            torch.testing.assert_close(tensor, torch.ones_like(tensor))

        replicated_tracker = nn.Linear(3, 2)
        replicated_tracker.register_buffer("spectral_state", torch.empty(2))
        with torch.no_grad():
            for tensor in (
                *replicated_tracker.parameters(),
                *replicated_tracker.buffers(),
            ):
                tensor.fill_(float(rank + 1))

        GANVideoModel._synchronize_replicated_tracker_state(replicated_tracker)

        for tensor in (
            *replicated_tracker.parameters(),
            *replicated_tracker.buffers(),
        ):
            torch.testing.assert_close(tensor, torch.ones_like(tensor))

        dist.barrier()

    @unittest.skipUnless(
        int(os.environ.get("WORLD_SIZE", "1")) > 1 and torch.cuda.is_available(),
        "requires a multi-GPU torchrun",
    )
    def test_distributed_bucketed_tracker_gradients_match_rank_average(self) -> None:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        owns_process_group = not dist.is_initialized()
        if owns_process_group:
            dist.init_process_group("nccl")
            self.addCleanup(dist.destroy_process_group)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        tracker = nn.Linear(4, 3).cuda(local_rank)
        for parameter in tracker.parameters():
            parameter.grad = torch.full_like(parameter, float(rank + 1))
        model = self._model_with_tracker(tracker)

        model.on_after_backward()

        model.wait_for_pending_tracker_reductions()
        expected = (world_size + 1) / 2
        for parameter in tracker.parameters():
            torch.testing.assert_close(
                parameter.grad, torch.full_like(parameter, expected)
            )
        dist.barrier()

    @unittest.skipUnless(
        int(os.environ.get("WORLD_SIZE", "1")) > 1 and torch.cuda.is_available(),
        "requires a multi-GPU torchrun",
    )
    def test_fsdp_discriminator_step_then_frozen_generator_backward(self) -> None:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        owns_process_group = not dist.is_initialized()
        if owns_process_group:
            dist.init_process_group("nccl")
            self.addCleanup(dist.destroy_process_group)
        world_size = dist.get_world_size()
        device = torch.device("cuda", local_rank)
        mesh = init_device_mesh("cuda", (world_size,))

        tracker = TextConditionedEnergyTracker(
            text_dim=6,
            feat_dim=4,
            hidden_dim=16,
            time_dim=8,
            depth=1,
            num_heads=2,
            compute_dtype="bf16",
            force_math_attention=True,
        ).to(device)
        with torch.no_grad():
            tracker.out_proj.weight.normal_(std=0.02)
        broadcast_unsharded_model_states(tracker, mesh)
        fully_shard(
            tracker,
            mesh=mesh,
            mp_policy=MixedPrecisionPolicy(reduce_dtype=torch.float32),
            reshard_after_forward=True,
        )
        optimizer = torch.optim.AdamW(tracker.parameters(), lr=1.0e-3)
        text = torch.randn(2, 3, 6, device=device, dtype=torch.bfloat16)
        time = torch.rand(2, device=device, dtype=torch.bfloat16)
        real = torch.randn(2, 4, 4, device=device, dtype=torch.bfloat16)
        fake = torch.randn(
            2,
            4,
            4,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )

        discriminator_loss = (
            tracker(text, fake.detach(), time, token_grid_shape=(1, 2, 2)).mean()
            - tracker(text, real, time, token_grid_shape=(1, 2, 2)).mean()
        )
        discriminator_loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        buffers_before = {
            name: buffer.detach().clone()
            for name, buffer in tracker.named_buffers()
            if name.endswith(("weight_u", "weight_v"))
        }

        with (
            _freeze_parameters(tracker),
            _freeze_spectral_norm_updates(tracker),
        ):
            generator_loss = -tracker(
                text,
                fake,
                time,
                token_grid_shape=(1, 2, 2),
            ).mean()
        generator_loss.backward()

        self.assertIsNotNone(fake.grad)
        self.assertTrue(torch.isfinite(fake.grad).all())
        self.assertTrue(all(parameter.grad is None for parameter in tracker.parameters()))
        for name, expected in buffers_before.items():
            actual = dict(tracker.named_buffers())[name]
            torch.testing.assert_close(actual, expected)
            reference = actual.detach().clone()
            dist.broadcast(reference, src=0)
            torch.testing.assert_close(actual, reference)
        dist.barrier()


if __name__ == "__main__":
    unittest.main()
