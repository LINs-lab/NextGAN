"""Multi-GPU parity checks for exact tracker context parallelism.

Run with:
    torchrun --standalone --nproc_per_node=2 -m unittest \
        tests.test_tracker_context_parallel
"""

from __future__ import annotations

import copy
import math
import os
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from method.objectives.tracker import (
    RecomputeNextGANFunction,
    TextConditionedEnergyTracker,
    _nextgan_residual,
)
from method.models.nextgan import _context_parallel_mean, _token_shard


def _matching_objective(gradient, tracker, token_grid_shape):
    """Exercise the retained NextGAN residual on full or local query inputs."""
    if tracker.is_context_parallel_enabled and gradient.shape[1] == math.prod(token_grid_shape):
        gradient = _token_shard(
            gradient, dist.get_world_size(tracker._cp_group), dist.get_rank(tracker._cp_group)
        )
    target = torch.full_like(gradient, 0.125)
    residual, cp_size = _nextgan_residual(gradient, target, tracker, token_grid_shape)
    return cp_size * residual.square().flatten(1).sum(1) / (
        math.prod(token_grid_shape) * gradient.shape[-1]
    )


@unittest.skipUnless("RANK" in os.environ, "requires torchrun")
class TrackerContextParallelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dist.init_process_group("nccl")
        cls.device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(cls.device)

    @classmethod
    def tearDownClass(cls) -> None:
        dist.destroy_process_group()

    def test_energy_input_gradient_and_second_order_matching_loss_match(self) -> None:
        self.assertEqual(dist.get_world_size(), 2)
        torch.manual_seed(17)
        reference = TextConditionedEnergyTracker(
            text_dim=6,
            feat_dim=4,
            hidden_dim=8,
            depth=1,
            num_heads=2,
            compute_dtype="float32",
            force_math_attention=True,
            energy_reduction="sum",
        ).to(self.device).eval()
        with torch.no_grad():
            reference.out_proj.weight.normal_(std=0.1)
        parallel = copy.deepcopy(reference)
        parallel.set_context_parallel_group(dist.group.WORLD)

        torch.manual_seed(23)
        text = torch.randn(1, 3, 6, device=self.device)
        time = torch.rand(1, device=self.device)
        mask = torch.ones(1, 3, dtype=torch.bool, device=self.device)
        tokens_ref = torch.randn(1, 8, 4, device=self.device, requires_grad=True)
        tokens_cp = tokens_ref.detach().clone().requires_grad_(True)

        energy_ref = reference(
            text, tokens_ref, time, mask, token_grid_shape=(2, 2, 2)
        )
        gradient_ref = torch.autograd.grad(
            energy_ref.sum(), tokens_ref, create_graph=True
        )[0]
        matching_ref = _matching_objective(gradient_ref, reference, (2, 2, 2))

        energy_cp = parallel(
            text, tokens_cp, time, mask, token_grid_shape=(2, 2, 2)
        )
        gradient_cp = torch.autograd.grad(
            energy_cp.sum(), tokens_cp, create_graph=True
        )[0]
        matching_cp = _matching_objective(gradient_cp, parallel, (2, 2, 2))

        global_energy_cp = energy_cp.detach().clone()
        dist.all_reduce(global_energy_cp)
        global_energy_cp.div_(dist.get_world_size())
        self.assertTrue(
            torch.allclose(global_energy_cp, energy_ref, atol=2e-5, rtol=2e-5)
        )
        gathered_gradient = gradient_cp.detach().clone()
        dist.all_reduce(gathered_gradient)
        gathered_gradient.div_(dist.get_world_size())
        self.assertTrue(
            torch.allclose(gathered_gradient, gradient_ref, atol=2e-4, rtol=2e-4)
        )
        global_matching_cp = matching_cp.detach().clone()
        dist.all_reduce(global_matching_cp)
        global_matching_cp.div_(dist.get_world_size())
        self.assertTrue(
            torch.allclose(global_matching_cp, matching_ref, atol=3e-4, rtol=3e-4)
        )

        reference_grads = torch.autograd.grad(matching_ref.sum(), tuple(reference.parameters()))
        parallel_grads = torch.autograd.grad(matching_cp.sum(), tuple(parallel.parameters()))
        for (name, _), actual, expected in zip(
            reference.named_parameters(), parallel_grads, reference_grads, strict=True
        ):
            actual = actual.detach().clone()
            dist.all_reduce(actual)
            actual.div_(dist.get_world_size())
            difference = (actual - expected).abs().max().item()
            relative_error = (
                (actual - expected).norm() / expected.norm().clamp_min(1e-12)
            ).item()
            self.assertTrue(
                relative_error < 5e-3,
                f"{name}: max difference={difference}, "
                f"relative error={relative_error}, actual norm={actual.norm().item()}, "
                f"expected norm={expected.norm().item()}",
            )

    def test_nextgan_matches_unsharded_with_padding(self):
        self._check_nextgan("ulysses")

    def test_nextgan_ring_matches_unsharded_with_padding(self):
        self._check_nextgan("ring")

    def test_nextgan_ring_chunk_checkpoint_parity(self):
        for chunk in (2, 4, 8, None):
            for checkpoint in (True, False):
                with self.subTest(chunk=chunk, checkpoint=checkpoint):
                    self._check_nextgan("ring", chunk, checkpoint)

    def _check_nextgan(self, backend, chunk=None, checkpoint=None):
        torch.manual_seed(81)
        reference = TextConditionedEnergyTracker(
            text_dim=6, feat_dim=4, hidden_dim=8, depth=1, num_heads=2,
            compute_dtype="float32", force_math_attention=True,
            context_parallel_backend=backend, energy_reduction="sum",
        ).to(self.device).train()
        with torch.no_grad():
            reference.out_proj.weight.normal_(std=0.1)
        parallel = copy.deepcopy(reference)
        parallel.set_context_parallel_group(dist.group.WORLD)
        if checkpoint is not None:
            for block in parallel.spatial_blocks:
                block.ring_math_query_chunk_size = chunk
                block.checkpoint_query_chunks = checkpoint
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for count in (8, 7):
            grid = (1, 1, count)
            tokens = torch.randn(2, count, 4, device=self.device)
            target = torch.randn_like(tokens)
            text = torch.randn(2, 3, 6, device=self.device)
            time = torch.rand(2, device=self.device)
            values = []
            grads = []
            for tracker, query, displacement in (
                (reference, tokens, target),
                (parallel, _token_shard(tokens, world_size, rank),
                 _token_shard(target, world_size, rank)),
            ):
                discriminator = SimpleNamespace(
                    tracker=tracker,
                    energy=lambda x, c, t, m, *, token_grid_shape: tracker(
                        c, x, t, m, token_grid_shape=token_grid_shape
                    ),
                )
                if tracker is parallel:
                    tracker.refresh_spectral_norm()
                else:
                    with torch.no_grad():
                        discriminator.energy(query, text, time, None, token_grid_shape=grid)
                loss = RecomputeNextGANFunction.apply(
                    displacement, query, text, time, None, discriminator,
                    grid, *tuple(tracker.parameters()),
                ).mean()
                grads.append(torch.autograd.grad(loss, tuple(tracker.parameters())))
                values.append(loss.detach())
            dist.all_reduce(values[1])
            values[1].div_(world_size)
            torch.testing.assert_close(values[1], values[0], atol=3e-4, rtol=3e-4)
            for actual, expected in zip(grads[1], grads[0], strict=True):
                dist.all_reduce(actual)
                actual.div_(world_size)
                torch.testing.assert_close(actual, expected, atol=3e-4, rtol=5e-3)


    def test_local_token_input_matches_internal_context_parallel_slice(self) -> None:
        self.assertEqual(dist.get_world_size(), 2)
        torch.manual_seed(31)
        tracker = TextConditionedEnergyTracker(
            text_dim=6,
            feat_dim=4,
            hidden_dim=8,
            depth=1,
            num_heads=2,
            compute_dtype="float32",
            force_math_attention=True,
            energy_reduction="sum",
        ).to(self.device).eval()
        tracker.set_context_parallel_group(dist.group.WORLD)
        with torch.no_grad():
            tracker.out_proj.weight.normal_(std=0.1)

        text = torch.randn(1, 3, 6, device=self.device)
        time = torch.rand(1, device=self.device)
        mask = torch.ones(1, 3, dtype=torch.bool, device=self.device)
        full_tokens = torch.randn(
            1, 8, 4, device=self.device, requires_grad=True
        )
        local_tokens = (
            full_tokens.detach()
            .chunk(dist.get_world_size(), dim=1)[dist.get_rank()]
            .clone()
            .requires_grad_(True)
        )

        full_energy = tracker(
            text, full_tokens, time, mask, token_grid_shape=(2, 2, 2)
        )
        full_gradient = torch.autograd.grad(
            full_energy.sum(), full_tokens, create_graph=True
        )[0]
        full_local_gradient = full_gradient.chunk(
            dist.get_world_size(), dim=1
        )[dist.get_rank()]
        full_matching = _matching_objective(full_gradient, tracker, (2, 2, 2))

        local_energy = tracker(
            text,
            local_tokens,
            time,
            mask,
            token_grid_shape=(2, 2, 2),
        )
        local_gradient = torch.autograd.grad(
            local_energy.sum(), local_tokens, create_graph=True
        )[0]
        local_matching = _matching_objective(local_gradient, tracker, (2, 2, 2))

        torch.testing.assert_close(local_energy, full_energy, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(
            local_gradient, full_local_gradient, atol=2e-4, rtol=2e-4
        )
        torch.testing.assert_close(local_matching, full_matching, atol=3e-4, rtol=3e-4)

        parameters = tuple(tracker.parameters())
        full_parameter_grads = torch.autograd.grad(
            full_matching.sum(), parameters, retain_graph=False
        )
        local_parameter_grads = torch.autograd.grad(local_matching.sum(), parameters)
        for full_grad, local_grad in zip(
            full_parameter_grads, local_parameter_grads, strict=True
        ):
            torch.testing.assert_close(
                local_grad, full_grad, atol=3e-4, rtol=5e-3
            )

    def test_logistic_global_energy_and_replicated_gradients_match(self) -> None:
        """CP must reduce energy before softplus without shrinking model gradients."""
        world_size = dist.get_world_size()
        self.assertEqual(world_size, 2)
        torch.manual_seed(41)
        reference = TextConditionedEnergyTracker(
            text_dim=6,
            feat_dim=4,
            hidden_dim=8,
            depth=1,
            num_heads=2,
            compute_dtype="float32",
            force_math_attention=True,
        ).to(self.device).eval()
        with torch.no_grad():
            reference.out_proj.weight.normal_(std=0.1)
        parallel = copy.deepcopy(reference)
        parallel.set_context_parallel_group(dist.group.WORLD)

        torch.manual_seed(43)
        text = torch.randn(1, 3, 6, device=self.device)
        time = torch.rand(1, device=self.device)
        mask = torch.ones(1, 3, dtype=torch.bool, device=self.device)
        full_tokens = torch.randn(1, 8, 4, device=self.device, requires_grad=True)
        local_tokens = (
            full_tokens.detach()
            .chunk(world_size, dim=1)[dist.get_rank()]
            .clone()
            .requires_grad_(True)
        )

        reference_energy = reference(
            text, full_tokens, time, mask, token_grid_shape=(2, 2, 2)
        )
        reference_loss = F.softplus(-reference_energy).mean()
        reference_token_grad, *reference_parameter_grads = torch.autograd.grad(
            reference_loss,
            (full_tokens, *tuple(reference.parameters())),
        )

        local_energy = parallel(
            text, local_tokens, time, mask, token_grid_shape=(2, 2, 2)
        )
        global_energy = _context_parallel_mean(local_energy, dist.group.WORLD)
        parallel_loss = F.softplus(-global_energy).mean()
        local_token_grad, *parallel_parameter_grads = torch.autograd.grad(
            parallel_loss,
            (local_tokens, *tuple(parallel.parameters())),
        )

        torch.testing.assert_close(
            global_energy, reference_energy, atol=2e-5, rtol=2e-5
        )
        torch.testing.assert_close(
            parallel_loss, reference_loss, atol=2e-5, rtol=2e-5
        )
        expected_local_token_grad = reference_token_grad.chunk(
            world_size, dim=1
        )[dist.get_rank()] * world_size
        torch.testing.assert_close(
            local_token_grad,
            expected_local_token_grad,
            atol=2e-4,
            rtol=2e-4,
        )
        for (name, _), actual, expected in zip(
            parallel.named_parameters(),
            parallel_parameter_grads,
            reference_parameter_grads,
            strict=True,
        ):
            actual = actual.detach().clone()
            dist.all_reduce(actual)
            actual.div_(world_size)
            torch.testing.assert_close(
                actual,
                expected,
                atol=3e-4,
                rtol=5e-3,
                msg=lambda message, parameter=name: f"{parameter}: {message}",
            )

if __name__ == "__main__":
    unittest.main()
