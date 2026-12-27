from __future__ import annotations

import copy
import math
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from method.objectives.gan import VideoRepresentationDiscriminator
from method.objectives.tracker import (
    RecomputeNextGANFunction,
    TextConditionedEnergyTracker,
    TextConditionedTracker,
    _freeze_spectral_norm_updates,
    _nextgan_residual,
    trim_trailing_masked_text,
)
from method.conditioning import TextCondition
from method.models.nextgan import (
    GANVideoConfig,
    GANVideoModel,
    _freeze_parameters,
    _token_shard,
)
from method.models.representation_base import WanRepresentationModel


class _Representor(torch.nn.Module):
    feat_dim = 4

    def token_grid_shape(self, video):
        del video
        return (1, 2, 2)


class _ToyDiscriminator(torch.nn.Module):
    def __init__(self, *, loss_weight: float = 1.0) -> None:
        super().__init__()
        self.representor = _Representor()
        self.tracker = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.ones_(self.tracker.weight)
        self.loss_weight = loss_weight
        self.energy_calls = 0

    def normalize(self, tokens):
        return tokens

    def energy(
        self,
        tokens,
        text,
        t,
        text_mask,
        *,
        token_grid_shape,
    ):
        del text, t, text_mask, token_grid_shape
        self.energy_calls += 1
        return tokens.mean(dim=(1, 2)) * self.tracker.weight.flatten()[0]

class _RepresentationField(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.representor = torch.nn.Dropout(0.5)
        self.tracker = torch.nn.Dropout(0.5)


class TokenShardTest(unittest.TestCase):
    def test_matching_cp_reduction_excludes_padding(self):
        torch.manual_seed(91)
        gradient = torch.randn(2, 7, 3)
        target = torch.randn_like(gradient)
        expected = (gradient - target).square().flatten(1).mean(1)
        actual = torch.zeros_like(expected)
        tracker = SimpleNamespace(is_context_parallel_enabled=True, _cp_group=object())
        for rank in range(2):
            local_gradient = _token_shard(gradient * 2, 2, rank)
            local_target = _token_shard(target, 2, rank)
            if rank == 1:
                local_gradient[:, -1] = 100
                local_target[:, -1] = -100
            with patch("method.objectives.tracker.dist.get_world_size", return_value=2), patch(
                "method.objectives.tracker.dist.get_rank", return_value=rank
            ):
                residual, cp_size = _nextgan_residual(
                    local_gradient, local_target, tracker, (1, 1, 7)
                )
            actual += (
                cp_size * residual.square().flatten(1).sum(1)
                / gradient[0].numel() / 2
            )
        torch.testing.assert_close(actual, expected)

    def test_reuses_storage_for_already_contiguous_shard(self):
        value = torch.arange(24).reshape(1, 8, 3)
        shard = _token_shard(value, 2, 0)
        self.assertTrue(shard.is_contiguous())
        self.assertEqual(
            shard.untyped_storage().data_ptr(), value.untyped_storage().data_ptr()
        )

    def test_materializes_noncontiguous_multi_batch_shard(self):
        value = torch.arange(48).reshape(2, 8, 3)
        expected = value[:, :4]
        shard = _token_shard(value, 2, 0)
        self.assertTrue(shard.is_contiguous())
        torch.testing.assert_close(shard, expected)
        self.assertNotEqual(
            shard.untyped_storage().data_ptr(), value.untyped_storage().data_ptr()
        )

    def test_pads_nondivisible_token_suffix_before_sharding(self):
        value = torch.arange(21).reshape(1, 7, 3)
        first = _token_shard(value, 2, 0)
        second = _token_shard(value, 2, 1)
        self.assertEqual(first.shape, (1, 4, 3))
        self.assertEqual(second.shape, (1, 4, 3))
        torch.testing.assert_close(torch.cat((first, second), dim=1)[:, :7], value)
        torch.testing.assert_close(second[:, -1], torch.zeros_like(second[:, -1]))

    def test_gan_normalizes_only_local_tokens_with_matching_gradients(self):
        model = GANVideoModel.__new__(GANVideoModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(
            max_simulation_steps=1,
            latent_feature_spatial_pool=(1, 1),
        )
        discriminator = _ToyDiscriminator()
        discriminator.representor = _Representor()
        model.discriminators = torch.nn.ModuleList([discriminator])
        clean = torch.zeros(2, 1, 1, 1, 1)
        rollout = SimpleNamespace(
            output=clean, trajectory=(torch.ones(2, 1), torch.zeros(2, 1)),
            pre_final_latent=None, final_noise=None,
        )
        normalize = VideoRepresentationDiscriminator.normalize.__get__(discriminator)
        for dtype in (torch.float32, torch.bfloat16):
            for parts in (1, 2, 8):
                for mode in ("video", "latent_gathered", "latent_local"):
                    for rank in range(parts):
                        with self.subTest(dtype=dtype, parts=parts, mode=mode, rank=rank):
                            original = torch.randn(2, 7, 3, dtype=dtype)
                            original[:, 2] = 0
                            baseline = original.clone().requires_grad_()
                            optimized = original.clone().requires_grad_()
                            expected = _token_shard(normalize(baseline), parts, rank)
                            local = mode == "latent_local" and parts > 1
                            features = _token_shard(optimized, parts, rank) if local else optimized
                            group = object() if parts > 1 else None
                            model.net = SimpleNamespace(_cp_group=group if local else None)
                            shapes = []

                            def recorded_normalize(tokens):
                                shapes.append(tokens.shape)
                                return normalize(tokens)

                            discriminator.normalize = recorded_normalize
                            with (
                                patch.object(model, "_prepare_conditioned_batch", return_value=(
                                    clean, None, None, torch.zeros(2, 1, 1), None,
                                )),
                                patch.object(model, "backward_simulation", return_value=(rollout.output, rollout.trajectory)),
                                patch.object(model, "_synchronized_seed", return_value=123),
                                patch.object(model, "_token_grids_for_latents", return_value=((1, 1, 7),)),
                                patch.object(model, "_uses_latent_representations", return_value=mode != "video"),
                                patch.object(model, "_tracker_context_parallel_group", return_value=group),
                                patch.object(model, "_represent", return_value=(features,)),
                                patch.object(model, "_represent_latent", return_value=(features,)),
                                patch("method.models.nextgan.dist.get_world_size", return_value=parts),
                                patch("method.models.nextgan.dist.get_rank", return_value=rank),
                                patch("method.models.nextgan.dist.get_process_group_ranks", return_value=list(range(parts))),
                            ):
                                _, detached, _, state = model._prepare_gan_batch(
                                    {}, 0, include_real=False,
                                )
                            actual = state.graph_fake_tokens[0]
                            self.assertEqual(shapes, [expected.shape])
                            self.assertFalse(detached[0].requires_grad)
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                            upstream = torch.randn_like(expected)
                            expected_grad = torch.autograd.grad(expected, baseline, upstream)[0]
                            actual_grad = torch.autograd.grad(actual, optimized, upstream)[0]
                            self.assertTrue(torch.isfinite(actual_grad).all())
                            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def _toy_gan(
    *,
    loss_mode: str,
    loss_weights: tuple[float, ...] = (1.0,),
):
    model = GANVideoModel.__new__(GANVideoModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        loss_mode=loss_mode,
        tracker_context_parallel=False,
    )
    model.discriminators = torch.nn.ModuleList(
        [_ToyDiscriminator(loss_weight=weight) for weight in loss_weights]
    )
    real = [torch.full((2, 4, 3), 2.0 + index) for index in range(len(loss_weights))]
    fake = [
        torch.full((2, 4, 3), 0.5 + index, requires_grad=True)
        for index in range(len(loss_weights))
    ]

    def prepare(self, data_batch, iteration=0):
        del self, data_batch, iteration
        state = SimpleNamespace(
            graph_fake_tokens=tuple(fake),
            tracker_time=torch.zeros(2),
            text_embeddings=torch.zeros(2, 1, 1),
            text_mask=torch.ones(2, 1, dtype=torch.bool),
            token_grids=[(1, 2, 2)] * len(loss_weights),
        )
        return (
            real,
            fake,
            torch.zeros(2),
            state,
        )

    model._prepare_gan_batch = MethodType(prepare, model)
    return model, real, fake


def _tracker(**kwargs) -> TextConditionedEnergyTracker:
    return TextConditionedEnergyTracker(
        text_dim=6,
        feat_dim=4,
        hidden_dim=8,
        time_dim=8,
        depth=1,
        num_heads=2,
        compute_dtype="float32",
        **kwargs,
    )


class EnergyTrackerTest(unittest.TestCase):
    def test_ring_math_dtype_is_validated_and_propagated(self) -> None:
        tracker = _tracker(ring_math_dtype="bfloat16")
        self.assertTrue(
            all(
                block.ring_math_dtype == torch.bfloat16
                for block in tracker.spatial_blocks
            )
        )
        with self.assertRaisesRegex(ValueError, "ring_math_dtype"):
            _tracker(ring_math_dtype="float16")

    def test_trims_only_text_suffix_masked_for_entire_batch(self) -> None:
        text = torch.randn(2, 6, 6, requires_grad=True)
        mask = torch.tensor(
            [
                [True, False, True, False, False, False],
                [True, True, False, True, False, False],
            ]
        )

        trimmed_text, trimmed_mask = trim_trailing_masked_text(text, mask)

        self.assertEqual(tuple(trimmed_text.shape), (2, 4, 6))
        torch.testing.assert_close(trimmed_text, text[:, :4])
        torch.testing.assert_close(trimmed_mask, mask[:, :4])
        trimmed_text.sum().backward()
        expected_grad = torch.zeros_like(text)
        expected_grad[:, :4] = 1
        torch.testing.assert_close(text.grad, expected_grad)

    def test_text_trimming_handles_empty_and_unmasked_prompts(self) -> None:
        for length, fill, expected_length in ((0, False, 0), (6, False, 0), (6, True, 6)):
            with self.subTest(length=length, fill=fill):
                text = torch.randn(2, length, 3, requires_grad=True)
                mask = torch.full((2, length), fill, dtype=torch.bool)
                trimmed, trimmed_mask = trim_trailing_masked_text(text, mask)
                self.assertEqual(trimmed.shape, (2, expected_length, 3))
                torch.testing.assert_close(trimmed_mask, mask[:, :expected_length])
                trimmed.sum().backward()
                torch.testing.assert_close(text.grad, torch.full_like(text, int(fill)))
        text = torch.randn(2, 6, 3)
        trimmed, mask = trim_trailing_masked_text(text, None)
        self.assertIs(trimmed, text)
        self.assertIsNone(mask)

    def test_tracker_uses_zero_initialized_type_embeddings(self) -> None:
        tracker = _tracker()
        torch.testing.assert_close(
            tracker.type_embeddings, torch.zeros_like(tracker.type_embeddings)
        )

    def test_summed_potential_scales_input_gradient_by_token_count(self):
        torch.manual_seed(93)
        tracker = _tracker(force_math_attention=True).eval()
        with torch.no_grad():
            tracker.out_proj.weight.normal_(std=0.1)
        query = torch.randn(2, 4, 4, requires_grad=True)
        text = torch.randn(2, 3, 6)
        time = torch.ones(2)
        mean_energy = tracker(text, query, time, token_grid_shape=(1, 2, 2))
        mean_grad = torch.autograd.grad(mean_energy.sum(), query)[0]
        tracker.energy_reduction = "sum"
        sum_energy = tracker(text, query, time, token_grid_shape=(1, 2, 2))
        sum_grad = torch.autograd.grad(sum_energy.sum(), query)[0]
        torch.testing.assert_close(sum_energy, 4 * mean_energy)
        torch.testing.assert_close(sum_grad, 4 * mean_grad)

    def test_masked_text_tokens_do_not_change_joint_energy(self) -> None:
        torch.manual_seed(2)
        tracker = _tracker(force_math_attention=True)
        with torch.no_grad():
            tracker.out_proj.weight.normal_(std=0.1)
        text = torch.randn(1, 3, 6)
        changed = text.clone()
        changed[:, 2].add_(1000)
        tokens = torch.randn(1, 4, 4)
        time = torch.rand(1)
        mask = torch.tensor([[True, True, False]])
        with _freeze_spectral_norm_updates(tracker):
            expected = tracker(
                text, tokens, time, mask, token_grid_shape=(1, 2, 2)
            )
            actual = tracker(
                changed, tokens, time, mask, token_grid_shape=(1, 2, 2)
            )
        torch.testing.assert_close(actual, expected)


    def test_position_embedding_is_cached_by_shape_device_and_dtype(self) -> None:
        tracker = TextConditionedTracker(
            text_dim=6,
            feat_dim=4,
            hidden_dim=8,
            time_dim=8,
            depth=1,
            num_heads=2,
            compute_dtype="float32",
        )

        first = tracker._position_embedding(
            (1, 2, 2), torch.device("cpu"), torch.float32
        )
        second = tracker._position_embedding(
            (1, 2, 2), torch.device("cpu"), torch.float32
        )
        different_dtype = tracker._position_embedding(
            (1, 2, 2), torch.device("cpu"), torch.bfloat16
        )

        self.assertIs(first, second)
        self.assertIsNot(first, different_dtype)
        self.assertIsNotNone(tracker._position_embedding_cache)
        tracker.to(dtype=torch.float64)
        self.assertIsNone(tracker._position_embedding_cache)

    def test_output_is_per_sample_and_samples_are_independent(self) -> None:
        torch.manual_seed(7)
        tracker = _tracker()
        text = torch.randn(2, 3, 6)
        tokens = torch.randn(2, 4, 4)
        time = torch.tensor([0.25, 0.75])

        energy = tracker(text, tokens, time, token_grid_shape=(1, 2, 2))
        changed = tokens.clone()
        changed[1].add_(5.0)
        changed_energy = tracker(
            text, changed, time, token_grid_shape=(1, 2, 2)
        )

        self.assertEqual(tuple(energy.shape), (2,))
        torch.testing.assert_close(energy[0], changed_energy[0])

    def test_energy_gradient_supports_second_order_parameter_gradients(self) -> None:
        torch.manual_seed(11)
        tracker = _tracker(force_math_attention=True)
        tokens = torch.randn(2, 4, 4, requires_grad=True)
        energy = tracker(
            torch.randn(2, 3, 6),
            tokens,
            torch.rand(2),
            token_grid_shape=(1, 2, 2),
        )
        token_grad = torch.autograd.grad(energy.sum(), tokens, create_graph=True)[0]
        penalty = token_grad.square().flatten(1).sum(1).mean()
        penalty.backward()

        parameter_grads = [
            parameter.grad
            for parameter in tracker.parameters()
            if parameter.requires_grad
        ]
        self.assertTrue(any(grad is not None for grad in parameter_grads))
        self.assertTrue(
            all(
                torch.isfinite(grad).all()
                for grad in parameter_grads
                if grad is not None
            )
        )

    def test_vector_tracker_returns_directions_and_preserves_input_gradients(self) -> None:
        torch.manual_seed(13)
        tracker = TextConditionedTracker(
            text_dim=6,
            feat_dim=4,
            hidden_dim=8,
            time_dim=8,
            depth=1,
            num_heads=2,
            compute_dtype="float32",
        )
        self.assertFalse(hasattr(tracker, "refine"))
        self.assertFalse(hasattr(tracker, "use_potential_grad"))
        with torch.no_grad():
            tracker.out_proj.weight.normal_(std=0.1)
        text = torch.randn(2, 3, 6)
        tokens = torch.randn(2, 4, 4, requires_grad=True)
        time = torch.rand(2)
        output = tracker(
            text,
            tokens,
            time,
            None,
            token_grid_shape=(1, 2, 2),
        )
        self.assertEqual(tuple(output.shape), tuple(tokens.shape))
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(tokens.grad).all())
        self.assertGreater(tokens.grad.abs().sum().item(), 0)
        self.assertTrue(
            any(
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
                for parameter in tracker.parameters()
            )
        )

    def test_vector_tracker_rejects_retired_potential_selector(self) -> None:
        for value in (False, True):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "use_potential_grad"):
                TextConditionedTracker(text_dim=6, feat_dim=4, use_potential_grad=value)

    def test_frozen_generator_tracker_does_not_update_spectral_buffers(self) -> None:
        tracker = _tracker()
        tracker.train()
        before = {
            name: buffer.detach().clone()
            for name, buffer in tracker.named_buffers()
            if name.endswith(("weight_u", "weight_v"))
        }
        tokens = torch.randn(2, 4, 4, requires_grad=True)

        with (
            _freeze_parameters(tracker),
            _freeze_spectral_norm_updates(tracker),
        ):
            energy = tracker(
                torch.randn(2, 3, 6),
                tokens,
                torch.rand(2),
                token_grid_shape=(1, 2, 2),
            )
        energy.sum().backward()

        for name, expected in before.items():
            torch.testing.assert_close(dict(tracker.named_buffers())[name], expected)
        self.assertIsNotNone(tokens.grad)
        self.assertTrue(
            all(parameter.grad is None for parameter in tracker.parameters())
        )

    def test_joint_tracker_state_keys(self) -> None:
        tracker = TextConditionedTracker(
            text_dim=6,
            feat_dim=4,
            hidden_dim=8,
            time_dim=8,
            depth=1,
            num_heads=2,
            compute_dtype="float32",
        )
        expected_keys = {
            "type_embeddings",
            "text_proj.0.weight_orig",
            "text_proj.0.weight_u",
            "text_proj.0.weight_v",
            "time_mlp.0.weight_orig",
            "time_mlp.0.weight_u",
            "time_mlp.0.weight_v",
            "x_proj.0.weight_orig",
            "x_proj.0.weight_u",
            "x_proj.0.weight_v",
            "spatial_blocks.0.qkv.weight_orig",
            "spatial_blocks.0.qkv.weight_u",
            "spatial_blocks.0.qkv.weight_v",
            "spatial_blocks.0.proj.weight_orig",
            "spatial_blocks.0.proj.weight_u",
            "spatial_blocks.0.proj.weight_v",
            "spatial_blocks.0.mlp.0.weight_orig",
            "spatial_blocks.0.mlp.0.weight_u",
            "spatial_blocks.0.mlp.0.weight_v",
            "spatial_blocks.0.mlp.2.weight_orig",
            "spatial_blocks.0.mlp.2.weight_u",
            "spatial_blocks.0.mlp.2.weight_v",
            "out_proj.weight",
        }
        self.assertEqual(set(tracker.state_dict()), expected_keys)


class GANLossTest(unittest.TestCase):
    def test_skipping_metrics_preserves_loss_and_tracker_gradients(self) -> None:
        for mode in ("logistic", "nextgan"):
            with self.subTest(mode=mode):
                model, _, _ = _toy_gan(
                    loss_mode=mode, )
                reference = copy.deepcopy(model)
                torch.manual_seed(117)
                metrics, expected, _ = reference._compute_discriminator_step({}, 0)
                expected.backward()
                torch.manual_seed(117)
                skipped, actual, _ = model._compute_discriminator_step(
                    {}, 0, collect_metrics=False
                )
                actual.backward()
                expected_keys = {"discriminator_loss"}
                if mode == "logistic":
                    expected_keys.update(("real_loss", "fake_loss"))
                elif mode == "nextgan":
                    expected_keys.add("nextgan_loss")
                self.assertEqual(set(metrics), expected_keys)
                self.assertEqual(skipped, {})
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for parameter, expected_parameter in zip(
                    model.discriminators[0].tracker.parameters(),
                    reference.discriminators[0].tracker.parameters(),
                    strict=True,
                ):
                    torch.testing.assert_close(
                        parameter.grad, expected_parameter.grad, rtol=0, atol=0
                    )

    def test_logistic_losses_match_closed_form_and_isolate_gradients(self) -> None:
        model, real, fake = _toy_gan(
            loss_mode="logistic", )
        discriminator = model.discriminators[0]
        metrics, discriminator_loss, state = model._compute_discriminator_step(
            {}, iteration=0
        )
        real_energy = real[0].mean(dim=(1, 2))
        fake_energy = fake[0].detach().mean(dim=(1, 2))
        expected = (
            torch.nn.functional.softplus(-real_energy).mean()
            + torch.nn.functional.softplus(fake_energy).mean()
        )
        torch.testing.assert_close(discriminator_loss, expected)
        torch.testing.assert_close(metrics["discriminator_loss"], expected)
        self.assertEqual(discriminator.energy_calls, 1)

        discriminator_loss.backward()
        self.assertIsNotNone(discriminator.tracker.weight.grad)
        self.assertIsNone(fake[0].grad)

        discriminator.tracker.weight.grad = None
        _, generator_loss = model._compute_generator_step(state)
        generator_loss.backward()
        self.assertIsNone(discriminator.tracker.weight.grad)
        self.assertIsNotNone(fake[0].grad)





    def test_nextgan_matches_linear_loss_and_parameter_gradient(self):
        model, real, fake = _toy_gan(
            loss_mode="nextgan", )
        metrics, loss, state = model._compute_discriminator_step({}, iteration=0)
        residual = 1.0 / 12 - (real[0] - fake[0].detach())
        expected = residual.square().mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        torch.testing.assert_close(
            model.discriminators[0].tracker.weight.grad,
            2.0 * residual.mean().reshape(1, 1) / residual[0].numel(),
        )
        self.assertIsNone(fake[0].grad)
        self.assertNotIn("potential_gap", metrics)
        self.assertNotIn("grad_penalty", metrics)
        self.assertEqual(model.discriminators[0].energy_calls, 3)
        model.discriminators[0].representor = _Representor()
        _, g_loss = model._compute_generator_step(state)
        torch.testing.assert_close(g_loss, -fake[0].mean())
        discriminator = model.discriminators[0]
        original_energy = discriminator.energy
        discriminator.tracker.energy_reduction = "sum"
        token_count = math.prod(state.token_grids[0])
        with patch.object(
            discriminator, "energy",
            side_effect=lambda *args, **kwargs: token_count * original_energy(*args, **kwargs),
        ):
            _, summed_g_loss = model._compute_generator_step(state)
        torch.testing.assert_close(summed_g_loss, g_loss)
        actual_grad = torch.autograd.grad(summed_g_loss, fake[0], retain_graph=True)[0]
        expected_grad = torch.autograd.grad(g_loss, fake[0], retain_graph=True)[0]
        torch.testing.assert_close(actual_grad, expected_grad)


    def test_nextgan_recompute_matches_nonlinear_autograd(self):
        torch.manual_seed(71)
        tracker = _tracker(force_math_attention=True).eval()
        discriminator = VideoRepresentationDiscriminator(_Representor(), tracker={})
        discriminator.tracker = tracker
        tokens = torch.randn(2, 4, 4, requires_grad=True)
        target = torch.randn_like(tokens, requires_grad=True)
        text = torch.randn(2, 3, 6)
        time = torch.rand(2)
        params = tuple(tracker.parameters())
        actual_loss = RecomputeNextGANFunction.apply(
            target, tokens, text, time, None, discriminator, (1, 2, 2), *params
        ).mean()
        actual = torch.autograd.grad(
            actual_loss, (*params, tokens, target), allow_unused=True
        )
        with _freeze_spectral_norm_updates(tracker):
            query = tokens.detach().requires_grad_(True)
            energy = discriminator.energy(
                query, text, time, None, token_grid_shape=(1, 2, 2)
            )
            gradient = torch.autograd.grad(energy.sum(), query, create_graph=True)[0]
            residual = gradient.float() - target.detach()
            expected_loss = residual.square().mean()
            expected = torch.autograd.grad(expected_loss, params, allow_unused=True)
        torch.testing.assert_close(actual_loss, expected_loss)
        for value, reference in zip(actual[:-2], expected, strict=True):
            torch.testing.assert_close(value, reference, atol=3e-5, rtol=3e-4)
        self.assertIsNone(actual[-2])
        self.assertIsNone(actual[-1])

    def test_matching_train_refresh_and_checkpoint_gradients(self):
        torch.manual_seed(93)
        model, _, _ = _toy_gan(loss_mode="nextgan", )
        discriminator = VideoRepresentationDiscriminator(_Representor(), tracker={})
        discriminator.tracker = _tracker(force_math_attention=True).train()
        with torch.no_grad():
            discriminator.tracker.out_proj.weight.normal_(std=0.1)
        model.discriminators[0] = discriminator
        reference = copy.deepcopy(discriminator)
        real = torch.randn(2, 4, 4)
        fake = torch.randn_like(real, requires_grad=True)
        text = torch.randn(2, 3, 6)
        time = torch.rand(2)
        state = SimpleNamespace(
            graph_fake_tokens=(fake,),
            tracker_time=time,
            text_embeddings=text,
            text_mask=None,
            token_grids=((1, 2, 2),),
        )
        batch = SimpleNamespace(
            normalized_real_tokens=(real,),
            detached_fake_tokens=(fake.detach(),),
            tracker_time=time,
            generator_state=state,
        )

        def buffers(module):
            return {
                name: value.clone()
                for name, value in module.named_buffers()
                if name.endswith(("weight_u", "weight_v"))
            }

        before = buffers(discriminator)
        alpha = torch.full((2, 1, 1), 0.25)
        mixed = alpha * real + (1 - alpha) * fake.detach()
        with torch.no_grad():
            reference.energy(mixed, text, time, None, token_grid_shape=(1, 2, 2))
        refreshed = buffers(reference)
        self.assertTrue(any(not torch.equal(before[n], refreshed[n]) for n in before))
        with (
            patch("method.models.nextgan.torch.rand", return_value=alpha),
            patch.object(discriminator, "energy", wraps=discriminator.energy) as energy,
        ):
            _, loss, _ = model._compute_discriminator_step({}, 0, prepared_batch=batch)
        # Only the actual GM forward remains; SN refresh must not run attention.
        self.assertEqual(energy.call_count, 1)
        torch.testing.assert_close(buffers(discriminator), refreshed, rtol=0, atol=0)
        loss.backward()
        torch.testing.assert_close(buffers(discriminator), refreshed, rtol=0, atol=0)
        self.assertIsNone(fake.grad)

        # Compare training checkpoint/recompute VJP with ordinary autograd.
        with _freeze_spectral_norm_updates(reference.tracker):
            query = mixed.detach().requires_grad_(True)
            energy = reference.energy(
                query, text, time, None, token_grid_shape=(1, 2, 2)
            )
            gradient = torch.autograd.grad(energy.sum(), query, create_graph=True)[0]
            residual = gradient - (real - fake.detach())
            expected = residual.square().mean()
            expected.backward()
        torch.testing.assert_close(loss, expected)
        for actual_param, expected_param in zip(
            discriminator.tracker.parameters(),
            reference.tracker.parameters(),
            strict=True,
        ):
            torch.testing.assert_close(
                actual_param.grad, expected_param.grad, atol=3e-5, rtol=3e-4
            )
        _, generator_loss = model._compute_generator_step(state)
        generator_loss.backward()
        torch.testing.assert_close(buffers(discriminator), refreshed, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(fake.grad).all())


    def test_multi_discriminator_loss_is_weighted_and_metrics_are_suffixed(self) -> None:
        model, _, _ = _toy_gan(
            loss_mode="logistic",
            loss_weights=(0.25, 2.0),
        )
        metrics, loss, _ = model._compute_discriminator_step({}, iteration=0)
        first = (
            torch.nn.functional.softplus(torch.tensor(-2.0))
            + torch.nn.functional.softplus(torch.tensor(0.5))
        )
        second = (
            torch.nn.functional.softplus(torch.tensor(-3.0))
            + torch.nn.functional.softplus(torch.tensor(1.5))
        )

        # The ensemble objective is the mean of weighted critic terms.
        torch.testing.assert_close(loss, (0.25 * first + 2.0 * second) / 2)
        torch.testing.assert_close(metrics["real_loss_0"] + metrics["fake_loss_0"], first)
        torch.testing.assert_close(metrics["real_loss_1"] + metrics["fake_loss_1"], second)


class GANVideoConfigTest(unittest.TestCase):
    def test_internvideo_combination_recipe_matches_representor_signature(self) -> None:
        import inspect

        from method.representations.internvideo_next.representor import (
            InternVideoNextRepresentor,
        )
        from method.configs.experiments.logistic.wan21_1p3b_internvideo_next_dinov3 import (
            make_config,
        )

        config = make_config()
        self.assertTrue(config.model.config.tracker_context_parallel)
        representor = dict(config.model.config.discriminators[0]["representor"])
        self.assertEqual(representor.pop("type"), "internvideo_next")
        parameters = inspect.signature(InternVideoNextRepresentor).parameters
        self.assertLessEqual(set(representor), set(parameters))

    def _kwargs(self):
        return {
            "net": object(),
            "tokenizer": object(),
            "conditioner": object(),
            "discriminators": [{"representor": {"type": "videomae"}}],
        }

    def test_accepts_multiple_critic_steps(self) -> None:
        config = GANVideoConfig(**self._kwargs(), critic_steps=2)
        self.assertEqual(config.critic_steps, 2)

    def test_nextgan_enables_math_attention_without_gp_weight(self):
        from method.objectives.discriminator_factory import build_discriminators

        config = GANVideoConfig(**self._kwargs(), loss_mode="nextgan")
        with patch("method.objectives.discriminator_factory.build_representation_modules") as build:
            build_discriminators(
                config.discriminators, torch.device("cpu"),
                loss_mode=config.loss_mode, )
        construct = build.call_args.args[2]
        discriminator = construct(_Representor(), {"tracker": {}})
        self.assertTrue(discriminator.force_math_attention)
        self.assertEqual(discriminator.tracker_cfg["energy_reduction"], "sum")

    def test_default_recipe_uses_one_complete_adversarial_batch(self) -> None:
        from method.configs.builders.logistic import make_config

        config = make_config()
        self.assertEqual(config.model.config.critic_steps, 2)
        self.assertEqual(config.model.config.max_simulation_steps, 4)
        self.assertFalse(hasattr(config.model.config, "v_loss_beta"))
        self.assertNotIn("enable_v_head", config.model.config.net)
        self.assertFalse(config.model.config.tracker_context_parallel)
        self.assertEqual(config.trainer.grad_accum_iter, 1)

    def test_recipe_configures_gan_update_rate(self) -> None:
        from method.configs.builders.logistic import make_config

        config = make_config(critic_steps=2)
        self.assertEqual(config.model.config.critic_steps, 2)
        self.assertEqual(config.trainer.grad_accum_iter, 1)
        self.assertEqual(config.model_parallel.context_parallel_size, 2)
        self.assertEqual(config.model.config.fsdp_shard_size, 4)
        self.assertEqual(
            config.model.config.discriminators[0]["representor"]["compute_dtype"],
            "bf16",
        )
        self.assertEqual(config.model.config.guidance_scale, 1.0)
        self.assertTrue(
            config.model.config.unconditional_embedding_path.endswith(
                "umT5_wan_negative_emb.pt"
            )
        )
        self.assertEqual(
            config.trainer.callbacks.qualitative_sample.sample_steps,
            (1, 2, 4),
        )



    def test_recipe_accepts_explicit_parallel_topology(self) -> None:
        from method.configs.builders.logistic import make_config

        config = make_config(context_parallel_size=4, fsdp_shard_size=8)

        self.assertEqual(config.model_parallel.context_parallel_size, 4)
        self.assertEqual(config.model.config.fsdp_shard_size, 8)

    def test_recipe_accepts_representor_compute_dtype(self) -> None:
        from method.configs.builders.logistic import make_config

        config = make_config(representor_compute_dtype="fp32")

        self.assertEqual(
            config.model.config.discriminators[0]["representor"]["compute_dtype"],
            "fp32",
        )

    def test_recipe_rejects_non_positive_parallel_sizes(self) -> None:
        from method.configs.builders.logistic import make_config

        for kwargs in (
            {"context_parallel_size": 0},
            {"fsdp_shard_size": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(
                ValueError, "must be positive"
            ):
                make_config(**kwargs)

    def test_recipe_rejects_invalid_critic_steps(self) -> None:
        from method.configs.builders.logistic import make_config

        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "critic_steps"
            ):
                make_config(critic_steps=value)

    def test_gan_cycles_rollout_steps_like_tbsm(self) -> None:
        model = GANVideoModel.__new__(GANVideoModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(max_simulation_steps=4)

        self.assertEqual(
            [model._simulation_steps(iteration) for iteration in range(5)],
            [1, 2, 3, 4, 1],
        )

    def test_gan_preparation_reuses_fake_representations(self) -> None:
        model = GANVideoModel.__new__(GANVideoModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(
            max_simulation_steps=4,
            tracker_context_parallel=False,
        )
        discriminator = _ToyDiscriminator()
        discriminator.representor = _Representor()
        normalize_calls = []

        def normalize(tokens):
            normalize_calls.append(tokens)
            return tokens

        discriminator.normalize = normalize
        model.discriminators = torch.nn.ModuleList([discriminator])
        model.tokenizer = SimpleNamespace(get_pixel_num_frames=lambda frames: frames)
        clean = torch.zeros(1, 1, 2, 1, 1)
        fake = torch.ones_like(clean, requires_grad=True)
        rollout_grad_modes = []
        rollout_output_requests = []

        model._prepare_conditioned_batch = MethodType(
            lambda self, batch: (
                clean,
                None,
                None,
                torch.zeros(1, 4, 1),
                torch.tensor([[True, False, False, False]]),
            ),
            model,
        )
        def backward_simulation(self, *args, **kwargs):
            del self, args
            rollout_grad_modes.append(kwargs["with_grad"])
            rollout_output_requests.append(
                (
                    kwargs.get("return_artifacts", False),
                )
            )
            return fake, (torch.ones(1, 1), torch.zeros(1, 1))

        model.backward_simulation = MethodType(backward_simulation, model)
        representation_calls = []

        def represent(self, value, *, requires_grad):
            del self
            representation_calls.append((value, requires_grad))
            return (value.flatten(1),)

        model._represent = MethodType(represent, model)

        _, discriminator_fake, discriminator_time, state = model._prepare_gan_batch(
            {}, iteration=0
        )
        generator_fake = state.graph_fake_tokens
        generator_time = state.tracker_time
        self.assertEqual(state.text_embeddings.shape, (1, 1, 1))
        torch.testing.assert_close(state.text_mask, torch.ones(1, 1, dtype=torch.bool))
        torch.testing.assert_close(generator_time, torch.ones(1, 1).squeeze(1))

        self.assertEqual(rollout_grad_modes, [True])
        self.assertEqual(rollout_output_requests, [(False,)])
        for name in ("initial_noise", "rollout_seed", "trajectory", "pre_final_latent"):
            self.assertFalse(hasattr(state, name))
        self.assertEqual(len(representation_calls), 2)
        self.assertIs(representation_calls[0][0], clean)
        self.assertFalse(representation_calls[0][1])
        self.assertIs(representation_calls[1][0], fake)
        self.assertTrue(representation_calls[1][1])
        self.assertEqual(len(normalize_calls), 2)
        self.assertIs(normalize_calls[-1], generator_fake[0])
        self.assertEqual(
            discriminator_fake[0].data_ptr(), generator_fake[0].data_ptr()
        )
        self.assertFalse(discriminator_fake[0].requires_grad)
        self.assertTrue(generator_fake[0].requires_grad)

        _, _, _, no_grad_state = model._prepare_gan_batch(
            {}, iteration=0, with_generator_graph=False,
        )
        self.assertFalse(rollout_grad_modes[-1])
        self.assertEqual(rollout_output_requests[-1], (False,))
        self.assertFalse(hasattr(no_grad_state, "trajectory"))
        for option in ("initial_noise", "rollout_seed", "trajectory", "pre_final_latent", "capture_replay"):
            with self.subTest(option=option), self.assertRaisesRegex(TypeError, option):
                model._prepare_gan_batch({}, iteration=0, **{option: None})
        torch.testing.assert_close(discriminator_time, generator_time)

    def test_pipeline_real_representations_are_collective_then_cp_sharded(self) -> None:
        model = GANVideoModel.__new__(GANVideoModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(decoder_pipeline_stages=4)
        group = object()
        full = torch.arange(8, dtype=torch.float32).view(1, 8, 1)
        calls = []

        def represent(self, value, *, requires_grad):
            calls.append((value, requires_grad))
            return (full,)

        model._represent = MethodType(represent, model)
        with (
            patch.object(
                model, "_tracker_context_parallel_group", return_value=group
            ),
            patch("method.models.nextgan.dist.get_world_size", return_value=4),
            patch("method.models.nextgan.dist.get_rank", return_value=2),
        ):
            local = model._represent_real_context_parallel(
                torch.zeros(1), ((2, 2, 2),)
            )

        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0][1])
        torch.testing.assert_close(local[0], full[:, 4:6])

    def test_rejects_invalid_critic_steps(self) -> None:
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "critic_steps"
            ):
                GANVideoConfig(**self._kwargs(), critic_steps=value)

    def test_rejects_unknown_loss_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "loss_mode"):
            GANVideoConfig(**self._kwargs(), loss_mode="unknown")

    def test_rejects_invalid_max_simulation_steps(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_simulation_steps"):
            GANVideoConfig(**self._kwargs(), max_simulation_steps=0)


    def test_nextgan_allows_decoder_pipeline(self) -> None:
        config = GANVideoConfig(
            **self._kwargs(),
            loss_mode="nextgan",
            tracker_context_parallel=True,
            decoder_pipeline_stages=2,
            decoder_pipeline_input_shape=(2, 4, 3, 2, 2),
        )
        self.assertEqual(config.decoder_pipeline_stages, 2)


class WanRepresentationModelTest(unittest.TestCase):
    def test_decode_uses_inference_path_without_active_autograd(self) -> None:
        class Tokenizer:
            def __init__(self):
                self.inference_calls = 0
                self.differentiable_calls = 0

            def decode(self, latent):
                self.inference_calls += 1
                return latent

            def decode_differentiable(self, latent):
                self.differentiable_calls += 1
                return latent

        model = WanRepresentationModel.__new__(WanRepresentationModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(
            decoder_pipeline_stages=1,
            decoder_pipeline_input_shape=None,
        )
        model.tokenizer = Tokenizer()
        latent = torch.zeros(1, requires_grad=True)

        model._decode(latent, requires_grad=False)
        with torch.no_grad():
            model._decode(latent, requires_grad=True)
        model._decode(latent, requires_grad=True)

        self.assertEqual(model.tokenizer.inference_calls, 2)
        self.assertEqual(model.tokenizer.differentiable_calls, 1)

    def test_reentrant_checkpoint_recomputes_decode_with_gradients(self) -> None:
        class Tokenizer:
            def __init__(self):
                self.inference_calls = 0
                self.differentiable_calls = 0

            def decode(self, latent):
                self.inference_calls += 1
                return latent.square()

            def decode_differentiable(self, latent):
                self.differentiable_calls += 1
                return latent.square()

        model = WanRepresentationModel.__new__(WanRepresentationModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(
            decoder_pipeline_stages=1,
            decoder_pipeline_input_shape=None,
        )
        model.tokenizer = Tokenizer()
        latent = torch.tensor([0.25], requires_grad=True)

        output = torch.utils.checkpoint.checkpoint(
            lambda value: model._decode(value, requires_grad=True),
            latent,
            use_reentrant=True,
        )
        output.sum().backward()

        self.assertEqual(model.tokenizer.inference_calls, 1)
        self.assertEqual(model.tokenizer.differentiable_calls, 1)
        self.assertIsNotNone(latent.grad)

    def test_validation_noise_is_reproducible_per_iteration(self) -> None:
        model = WanRepresentationModel.__new__(WanRepresentationModel)
        torch.nn.Module.__init__(model)
        like = torch.empty(2, 3)

        first = model._validation_noise(like, iteration=5)
        repeated = model._validation_noise(like, iteration=5)
        next_iteration = model._validation_noise(like, iteration=6)

        torch.testing.assert_close(first, repeated)
        self.assertFalse(torch.equal(first, next_iteration))

    def test_prepares_conditioned_batch_and_derives_text_mask(self) -> None:
        model = WanRepresentationModel.__new__(WanRepresentationModel)
        torch.nn.Module.__init__(model)
        model.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}

        def normalize(self, latents):
            del self
            return latents + 1

        def conditions(self, data_batch):
            condition = TextCondition(
                crossattn_emb=data_batch["t5_text_embeddings"]
            )
            return condition, condition

        model._normalize_cached_latents = MethodType(normalize, model)
        model._get_condition_uncondition = MethodType(conditions, model)
        sync_argument_counts = []

        cp_group = SimpleNamespace(size=lambda: 2)
        model.get_context_parallel_group = lambda: cp_group

        def sync(values, group):
            self.assertIs(group, cp_group)
            sync_argument_counts.append(len(values))
            return values

        patcher = patch("method.models.representation_base.broadcast_tensors", side_effect=sync)
        patcher.start()
        self.addCleanup(patcher.stop)
        batch = {
            "latents": torch.zeros(2, 1),
            "t5_text_embeddings": torch.tensor(
                [[[1.0], [0.0]], [[0.0], [2.0]]]
            ),
        }

        clean, condition, uncondition, text, text_mask = (
            model._prepare_conditioned_batch(batch)
        )

        torch.testing.assert_close(clean, torch.ones_like(clean))
        self.assertIs(condition, uncondition)
        self.assertTrue(condition.is_broadcasted)
        self.assertIs(text, condition.crossattn_emb)
        torch.testing.assert_close(
            text_mask,
            torch.tensor([[True, False], [False, True]]),
        )
        self.assertEqual(sync_argument_counts, [3])

        def distinct_conditions(self, data_batch):
            del self
            embedding = data_batch["t5_text_embeddings"]
            return (
                TextCondition(crossattn_emb=embedding),
                TextCondition(crossattn_emb=embedding.clone()),
            )

        model._get_condition_uncondition = MethodType(
            distinct_conditions, model
        )
        sync_argument_counts.clear()
        _, distinct_condition, distinct_uncondition, _, _ = (
            model._prepare_conditioned_batch(batch)
        )

        self.assertIsNot(distinct_condition, distinct_uncondition)
        self.assertTrue(distinct_condition.is_broadcasted)
        self.assertTrue(distinct_uncondition.is_broadcasted)
        self.assertEqual(sync_argument_counts, [4])

    def test_train_keeps_frozen_modules_in_eval_mode(self) -> None:
        model = WanRepresentationModel.__new__(WanRepresentationModel)
        torch.nn.Module.__init__(model)
        model.net = torch.nn.Dropout(0.5)
        model.conditioner = torch.nn.Dropout(0.5)
        model.tokenizer = torch.nn.Dropout(0.5)
        model.matchers = torch.nn.ModuleList([_RepresentationField()])

        model.eval()
        model.train()

        self.assertTrue(model.training)
        self.assertTrue(model.net.training)
        self.assertTrue(model.matchers[0].tracker.training)
        self.assertFalse(model.conditioner.training)
        self.assertFalse(model.tokenizer.training)
        self.assertFalse(model.matchers[0].representor.training)


class GANClosureOrderTest(unittest.TestCase):
    def test_generator_closure_observes_post_discriminator_step_state(self) -> None:
        test_case = self
        model = GANVideoModel.__new__(GANVideoModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(critic_steps=1, trainer_grad_accum_iter=1)
        model.set_gradient_accumulation_steps(1)
        discriminator_parameter = torch.nn.Parameter(torch.tensor(1.0))

        def prepare_batch(
            self,
            data_batch,
            iteration,
            **kwargs,
        ):
            del self, data_batch, iteration, kwargs
            return ((), (), torch.zeros(1), {"ready": True})

        def discriminator_step(
            self, data_batch, iteration, *, prepared_batch=None
        ):
            del self, data_batch, iteration, prepared_batch
            loss = discriminator_parameter.square()
            return {}, loss, {"ready": True}

        observed = []

        def generator_step(self, state):
            del self
            test_case.assertTrue(state["ready"])
            observed.append(float(discriminator_parameter.detach()))
            return {}, discriminator_parameter.new_zeros((), requires_grad=True)

        model._prepare_gan_batch = MethodType(prepare_batch, model)
        model._compute_discriminator_step = MethodType(discriminator_step, model)
        model._compute_generator_step = MethodType(generator_step, model)
        closures = [
            next(model.training_step_closures({}, iteration=0, grad_accum_iter=i))
            for i in range(2)
        ]
        optimizer = torch.optim.SGD([discriminator_parameter], lr=0.25)

        _, discriminator_loss = closures[0].closure()
        discriminator_loss.backward()
        optimizer.step()
        closures[1].closure()

        self.assertEqual(observed, [0.5])

    def test_two_critic_steps_and_generator_prepare_fresh_batches(self) -> None:
        model = GANVideoModel.__new__(GANVideoModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(critic_steps=2, trainer_grad_accum_iter=1)
        model.set_gradient_accumulation_steps(1)
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        prepare_calls = []
        discriminator_states = []

        def prepare_batch(
            self,
            data_batch,
            iteration,
            **kwargs,
        ):
            del self, iteration
            prepare_calls.append((data_batch["batch_id"], kwargs.get("initial_noise")))
            return ((), (), torch.zeros(1), {"batch_id": data_batch["batch_id"]})

        def discriminator_step(
            self, data_batch, iteration, *, prepared_batch=None
        ):
            del self, data_batch, iteration
            discriminator_states.append(prepared_batch)
            return {}, parameter.square(), prepared_batch.generator_state

        def generator_step(self, state):
            del self
            return {"batch_id": state["batch_id"]}, parameter.square()

        model._prepare_gan_batch = MethodType(prepare_batch, model)
        model._compute_discriminator_step = MethodType(discriminator_step, model)
        model._compute_generator_step = MethodType(generator_step, model)
        first = [
            next(model.training_step_closures(
                {"batch_id": 7 + i}, iteration=0, grad_accum_iter=i
            )) for i in range(3)
        ]

        self.assertEqual(
            [closure.name for closure in first],
            ["discriminator", "discriminator", "generator"],
        )
        self.assertEqual(
            [closure.optimizer_key for closure in first],
            ["discriminator", "discriminator", "net"],
        )
        first[0].closure()
        first[1].closure()
        metrics, _ = first[2].closure()
        self.assertEqual(metrics["batch_id"], 9)
        self.assertEqual(len(discriminator_states), 2)
        self.assertIsNot(discriminator_states[0], discriminator_states[1])
        self.assertEqual(prepare_calls, [(7, None), (8, None), (9, None)])

    def test_closures_do_not_retain_discriminator_batches(self) -> None:
        model = GANVideoModel.__new__(GANVideoModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(critic_steps=2, trainer_grad_accum_iter=1)
        model.set_gradient_accumulation_steps(1)
        prepare_calls = []

        def prepare_batch(
            self,
            data_batch,
            iteration,
            **kwargs,
        ):
            del self, iteration, kwargs
            prepare_calls.append(data_batch["batch_id"])
            state = {"ready": True}
            return ((), (), torch.zeros(1), state)

        def discriminator_step(
            self, data_batch, iteration, *, prepared_batch=None
        ):
            del self, data_batch, iteration
            return {}, torch.tensor(1.0, requires_grad=True), prepared_batch.generator_state

        def generator_step(self, state):
            return {}, torch.tensor(float(state["ready"]), requires_grad=True)

        model._prepare_gan_batch = MethodType(prepare_batch, model)
        model._compute_discriminator_step = MethodType(discriminator_step, model)
        model._compute_generator_step = MethodType(generator_step, model)

        first = [
            next(model.training_step_closures(
                {"batch_id": i + 1}, iteration=0, grad_accum_iter=i
            )) for i in range(3)
        ]
        first[0].closure()
        first[1].closure()
        _, generator_loss = first[2].closure()
        second = list(model.training_step_closures({"batch_id": 4}, iteration=1))
        second[0].closure()

        self.assertEqual(float(generator_loss.detach()), 1.0)
        self.assertEqual(prepare_calls, [1, 2, 3, 4])
        self.assertFalse(any(hasattr(spec.closure, "_prepared_batch") for spec in first))


if __name__ == "__main__":
    unittest.main()
