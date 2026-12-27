"""Multi-GPU parity tests for the streaming Ring Attention backend."""

from __future__ import annotations

import copy
import os
import unittest

import torch
import torch.distributed as dist

from method.objectives.tracker import TextConditionedEnergyTracker, _nextgan_residual
from method.runtime.distributed.ring_attention import streaming_ring_attention
from method.runtime.attention import attention


@unittest.skipUnless("RANK" in os.environ, "requires torchrun")
class RingAttentionDistributedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dist.init_process_group("nccl")
        cls.device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(cls.device)

    @classmethod
    def tearDownClass(cls) -> None:
        dist.destroy_process_group()

    def test_flash_forward_backward_matches_full_attention(self) -> None:
        world_size = dist.get_world_size()
        torch.manual_seed(17)
        full = torch.randn(
            1, world_size * 8, 12, 64,
            device=self.device, dtype=torch.bfloat16, requires_grad=True,
        )
        local = full.detach().chunk(world_size, dim=1)[dist.get_rank()].clone()
        local.requires_grad_(True)
        expected = attention(full, full, full).chunk(world_size, dim=1)[dist.get_rank()]
        actual = streaming_ring_attention(
            local, local, local, dist.group.WORLD, math_attention=False
        )
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

        expected.square().mean().backward()
        actual.square().mean().backward()
        expected_local_grad = full.grad.chunk(world_size, dim=1)[dist.get_rank()]
        torch.testing.assert_close(local.grad, expected_local_grad, atol=3e-2, rtol=3e-2)

    def test_masked_math_matches_full_attention_with_empty_ring_block(self) -> None:
        world_size = dist.get_world_size()
        if world_size < 2:
            self.skipTest("empty source-block coverage requires at least two ranks")
        torch.manual_seed(19)
        full = torch.randn(
            1, world_size * 4, 4, 8,
            device=self.device, dtype=torch.bfloat16,
        )
        local = full.chunk(world_size, dim=1)[dist.get_rank()].contiguous()
        mask = torch.ones(1, world_size * 4, device=self.device, dtype=torch.bool)
        mask[:, :4] = False
        query = local.transpose(1, 2).float()
        key = full.transpose(1, 2).float()
        scores = torch.matmul(query, key.transpose(-2, -1)) * (8 ** -0.5)
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        expected = torch.matmul(torch.softmax(scores, dim=-1), key).transpose(1, 2)
        actual = streaming_ring_attention(
            local,
            local,
            local,
            dist.group.WORLD,
            math_attention=True,
            key_padding_mask=mask,
            math_query_chunk_size=2,
        )
        torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.isfinite(actual).all())

    def test_math_recompute_matches_first_and_second_vjp(self) -> None:
        """The compact custom backward must preserve exact GP derivatives."""
        world_size = dist.get_world_size()
        torch.manual_seed(21)
        mask = torch.ones(
            1, world_size * 4, device=self.device, dtype=torch.bool
        )
        mask[:, world_size * 4 - 1] = False

        def evaluate(checkpoint_query_chunks: bool, math_dtype=torch.float32):
            query = torch.randn(
                1, 4, 2, 8, device=self.device, dtype=torch.float32,
                requires_grad=True,
            )
            key = torch.randn_like(query, requires_grad=True)
            value = torch.randn_like(query, requires_grad=True)
            output = streaming_ring_attention(
                query,
                key,
                value,
                dist.group.WORLD,
                math_attention=True,
                key_padding_mask=mask,
                math_query_chunk_size=2,
                checkpoint_query_chunks=checkpoint_query_chunks,
                double_backward_recompute=checkpoint_query_chunks,
                math_dtype=math_dtype,
            )
            first = torch.autograd.grad(
                output.square().sum(), (query, key, value), create_graph=True
            )
            second = torch.autograd.grad(
                sum(gradient.square().sum() for gradient in first),
                (query, key, value),
            )
            return output, first, second

        torch.manual_seed(21)
        expected = evaluate(False)
        torch.manual_seed(21)
        actual = evaluate(True)
        for expected_group, actual_group in zip(expected, actual, strict=True):
            expected_values = (
                expected_group if isinstance(expected_group, tuple)
                else (expected_group,)
            )
            actual_values = (
                actual_group if isinstance(actual_group, tuple)
                else (actual_group,)
            )
            for expected_value, actual_value in zip(
                expected_values, actual_values, strict=True
            ):
                torch.testing.assert_close(
                    actual_value, expected_value, atol=2e-4, rtol=2e-4
                )

        torch.manual_seed(21)
        bf16_expected = evaluate(False, torch.bfloat16)
        torch.manual_seed(21)
        bf16_actual = evaluate(True, torch.bfloat16)
        for derivative_order, (expected_group, actual_group) in enumerate(
            zip(bf16_expected, bf16_actual, strict=True)
        ):
            expected_values = (
                expected_group if isinstance(expected_group, tuple)
                else (expected_group,)
            )
            actual_values = (
                actual_group if isinstance(actual_group, tuple)
                else (actual_group,)
            )
            for expected_value, actual_value in zip(
                expected_values, actual_values, strict=True
            ):
                self.assertTrue(torch.isfinite(actual_value).all())
                if derivative_order < 2:
                    torch.testing.assert_close(
                        actual_value.float(),
                        expected_value.float(),
                        atol=5e-3,
                        rtol=5e-3,
                        msg=f"BF16 derivative order {derivative_order}",
                    )
                    continue
                relative_l2 = (
                    (actual_value.float() - expected_value.float()).norm()
                    / expected_value.float().norm().clamp_min(1e-12)
                )
                self.assertLess(
                    relative_l2.item(),
                    5e-2,
                    f"BF16 second-VJP relative L2 error: {relative_l2.item()}",
                )

    def test_math_recompute_second_vjp_matches_unsharded_attention(self) -> None:
        """Validate ring collectives against an independent full reference."""
        world_size = dist.get_world_size()
        if world_size < 2:
            self.skipTest("cross-rank double-backward coverage needs two ranks")
        rank = dist.get_rank()
        torch.manual_seed(101 + rank)
        local_values = tuple(
            torch.randn(1, 3, 2, 4, device=self.device, dtype=torch.float32)
            for _ in range(3)
        )

        full_values = []
        for local in local_values:
            gathered = [torch.empty_like(local) for _ in range(world_size)]
            dist.all_gather(gathered, local)
            full_values.append(torch.cat(gathered, dim=1).requires_grad_(True))
        full_query, full_key, full_value = full_values
        scores = torch.matmul(
            full_query.transpose(1, 2),
            full_key.transpose(1, 2).transpose(-2, -1),
        ) * (full_query.shape[-1] ** -0.5)
        full_output = torch.matmul(
            torch.softmax(scores, dim=-1), full_value.transpose(1, 2)
        ).transpose(1, 2)
        expected_first = torch.autograd.grad(
            full_output.square().sum(), full_values, create_graph=True
        )
        expected_second = torch.autograd.grad(
            sum(value.square().sum() for value in expected_first), full_values
        )

        local_query, local_key, local_value = tuple(
            value.detach().clone().requires_grad_(True) for value in local_values
        )
        local_output = streaming_ring_attention(
            local_query,
            local_key,
            local_value,
            dist.group.WORLD,
            math_attention=True,
            math_query_chunk_size=2,
            checkpoint_query_chunks=True,
            double_backward_recompute=True,
        )
        actual_first = torch.autograd.grad(
            local_output.square().sum(),
            (local_query, local_key, local_value),
            create_graph=True,
        )
        actual_second = torch.autograd.grad(
            sum(value.square().sum() for value in actual_first),
            (local_query, local_key, local_value),
        )

        for actual_group, expected_group in (
            (actual_first, expected_first),
            (actual_second, expected_second),
        ):
            for actual, expected in zip(actual_group, expected_group, strict=True):
                expected_local = expected.chunk(world_size, dim=1)[rank]
                torch.testing.assert_close(
                    actual, expected_local, atol=3e-4, rtol=3e-4
                )

    def test_tracker_matching_double_backward_is_finite(self) -> None:
        world_size = dist.get_world_size()
        torch.manual_seed(23)
        tracker = TextConditionedEnergyTracker(
            text_dim=6,
            feat_dim=4,
            hidden_dim=16,
            depth=1,
            num_heads=4,
            compute_dtype="float32",
            force_math_attention=True,
            context_parallel_backend="ring",
            energy_reduction="sum",
        ).to(self.device).eval()
        tracker.set_context_parallel_group(dist.group.WORLD)
        with torch.no_grad():
            tracker.out_proj.weight.normal_(std=0.1)
        local_tokens = torch.randn(
            1, 4, 4, device=self.device, requires_grad=True
        )
        video_count = 4 * world_size - 1
        energy = tracker(
            torch.randn(1, 3, 6, device=self.device),
            local_tokens,
            torch.rand(1, device=self.device),
            token_grid_shape=(1, 1, video_count),
        )
        gradient = torch.autograd.grad(
            energy.sum(), local_tokens, create_graph=True
        )[0]
        residual, cp_size = _nextgan_residual(
            gradient, torch.full_like(gradient, 0.125), tracker, (1, 1, video_count)
        )
        matching_loss = cp_size * residual.square().sum() / (video_count * gradient.shape[-1])
        named_parameters = tuple(tracker.named_parameters())
        parameter_grads = torch.autograd.grad(
            matching_loss, tuple(value for _, value in named_parameters)
        )
        invalid = [
            name
            for (name, _), value in zip(named_parameters, parameter_grads, strict=True)
            if not torch.isfinite(value).all()
        ]
        self.assertFalse(invalid, f"non-finite matching gradients: {invalid}")

    def test_joint_tracker_energy_matches_unsharded_reference(self) -> None:
        world_size = dist.get_world_size()
        torch.manual_seed(29)
        tracker = TextConditionedEnergyTracker(
            text_dim=6,
            feat_dim=4,
            hidden_dim=16,
            depth=1,
            num_heads=4,
            compute_dtype="float32",
            force_math_attention=True,
            context_parallel_backend="ring",
        ).to(self.device).eval()
        with torch.no_grad():
            tracker.out_proj.weight.normal_(std=0.1)
        reference = copy.deepcopy(tracker)
        tracker.set_context_parallel_group(dist.group.WORLD)
        local_tokens = torch.randn(1, 4, 4, device=self.device)
        gathered = [torch.empty_like(local_tokens) for _ in range(world_size)]
        dist.all_gather(gathered, local_tokens)
        video_count = 4 * world_size - 1
        full_tokens = torch.cat(gathered, dim=1)[:, :video_count]
        text = torch.randn(1, 3, 6, device=self.device)
        text_mask = torch.tensor([[True, True, False]], device=self.device)
        time = torch.rand(1, device=self.device)
        grid = (1, 1, video_count)
        local_energy = tracker(
            text, local_tokens, time, text_mask, token_grid_shape=grid
        )
        dist.all_reduce(local_energy)
        local_energy.div_(world_size)
        expected = reference(
            text, full_tokens, time, text_mask, token_grid_shape=grid
        )
        torch.testing.assert_close(local_energy, expected, atol=2e-5, rtol=2e-5)

    def test_shard_local_video_projection_matches_reference_parameter_gradient(self) -> None:
        world_size = dist.get_world_size()
        torch.manual_seed(31)
        tracker = TextConditionedEnergyTracker(
            text_dim=6,
            feat_dim=4,
            hidden_dim=16,
            depth=1,
            num_heads=4,
            compute_dtype="float32",
            force_math_attention=True,
            context_parallel_backend="ring",
        ).to(self.device).eval()
        with torch.no_grad():
            tracker.out_proj.weight.normal_(std=0.1)
        reference = copy.deepcopy(tracker)
        tracker.set_context_parallel_group(dist.group.WORLD)
        local_tokens = torch.randn(1, 4, 4, device=self.device)
        gathered = [torch.empty_like(local_tokens) for _ in range(world_size)]
        dist.all_gather(gathered, local_tokens)
        video_count = 4 * world_size - 1
        full_tokens = torch.cat(gathered, dim=1)[:, :video_count]
        text = torch.randn(1, 3, 6, device=self.device)
        mask = torch.tensor([[True, True, False]], device=self.device)
        time = torch.rand(1, device=self.device)
        grid = (1, 1, video_count)

        local_energy = tracker(
            text, local_tokens, time, mask, token_grid_shape=grid
        )
        local_grad = torch.autograd.grad(
            local_energy.sum(), tracker.x_proj[0].weight
        )[0]
        dist.all_reduce(local_grad)
        local_grad.div_(world_size)
        expected = reference(
            text, full_tokens, time, mask, token_grid_shape=grid
        )
        expected_grad = torch.autograd.grad(
            expected.sum(), reference.x_proj[0].weight
        )[0]

        # Reduce-scatter plus the replicated-gradient all-reduce changes the
        # FP32 accumulation order relative to one unsharded GEMM.
        torch.testing.assert_close(local_grad, expected_grad, atol=3e-4, rtol=3e-4)


if __name__ == "__main__":
    unittest.main()
