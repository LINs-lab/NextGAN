from __future__ import annotations

import unittest
from unittest import mock

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from method.representations.factory import REPRESENTOR_TYPES
from method.representations.latent_dit import LatentDiTRepresentor, validate_latent_layers
from method.backbones.lora import LoRALinear, LoRAConfig


class _TinyWan(nn.Module):
    dim = 4
    num_layers = 8
    patch_size = (1, 1, 1)

    def __init__(self):
        super().__init__()
        self.proj = LoRALinear(nn.Linear(4, 4), LoRAConfig(enabled=True, rank=1))
        self._cp_group = None

    def forward_features(
        self,
        x_B_C_T_H_W,
        timesteps_B_T,
        crossattn_emb,
        *,
        return_layers,
        skip_cp_input_broadcast,
    ):
        del timesteps_B_T, crossattn_emb, skip_cp_input_broadcast
        x = x_B_C_T_H_W.flatten(2).transpose(1, 2)
        outputs = {}
        for index in range(self.num_layers):
            x = self.proj(x) + 1.0
            if index in return_layers:
                outputs[index] = x
        return outputs


class _CheckpointedLinear(nn.Module):
    def __init__(self, module):
        super().__init__()
        self._checkpoint_wrapped_module = module
        self._checkpoint_enabled = True

    def forward(self, value):
        if not self._checkpoint_enabled:
            return self._checkpoint_wrapped_module(value)
        return checkpoint(
            self._checkpoint_wrapped_module, value, use_reentrant=False
        )


class _CheckpointedTinyWan(_TinyWan):
    def __init__(self):
        super().__init__()
        self.proj = _CheckpointedLinear(self.proj)


class LatentDiTRepresentorTest(unittest.TestCase):
    def test_factory_registration_and_single_layer(self):
        self.assertIs(REPRESENTOR_TYPES["latent_dit"], LatentDiTRepresentor)
        model = _TinyWan()
        # The production default is the 12th block (index 11); this tiny
        # eight-block fixture explicitly taps its final block instead.
        representor = LatentDiTRepresentor(layers=(7,))
        representor.bind_model(model)
        latent = torch.randn(2, 4, 1, 1, 2, requires_grad=True)
        text = torch.randn(2, 1, 4)
        output = representor.extract_latent_tokens(
            model, latent, text, requires_grad=True,
            timestep=latent.new_zeros(latent.shape[0], 1),
        )
        self.assertEqual(output.shape, (2, 2, 4))
        output.sum().backward()
        self.assertIsNotNone(latent.grad)
        self.assertTrue(all(not p.requires_grad for p in representor.parameters()))

    def test_token_grid_shape_uses_latent_patch_grid(self):
        model = _TinyWan()
        representor = LatentDiTRepresentor(layers=(0,))
        representor.bind_model(model)
        self.assertEqual(
            representor.token_grid_shape(torch.empty(1, 4, 3, 5, 7)),
            (3, 5, 7),
        )

    def test_multiple_independent_layers_share_one_teacher_pass_without_fusion(self):
        model = _TinyWan()
        representor = LatentDiTRepresentor(layers=(0,))
        latent = torch.randn(1, 4, 1, 1, 2, requires_grad=True)
        text = torch.randn(1, 1, 4)
        time = latent.new_zeros(latent.shape[0], 1)
        noise = torch.zeros_like(latent)
        with mock.patch.object(model, "forward_features", wraps=model.forward_features) as forward:
            separate = representor.extract_latent_tokens_for_layers(
                model, latent, text, layers=(0, 7), requires_grad=True,
                timestep=time, feature_noise=noise,
            )
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(set(separate), {0, 7})
        for layer in (0, 7):
            actual = LatentDiTRepresentor(layers=(layer,)).extract_latent_tokens(
                model, latent, text, requires_grad=True, timestep=time,
                feature_noise=noise,
            )
            torch.testing.assert_close(actual, separate[layer])
        sum(value.square().mean() for value in separate.values()).backward()
        self.assertTrue(torch.isfinite(latent.grad).all())
        self.assertGreater(latent.grad.abs().sum().item(), 0)

    def test_each_field_requires_exactly_one_nonnegative_layer(self):
        self.assertEqual(validate_latent_layers([7]), (7,))
        for layers in ((), (0, 7), (7, 7), (-1,), None, "7"):
            with self.subTest(layers=layers), self.assertRaisesRegex(ValueError, "layers"):
                LatentDiTRepresentor(layers=layers)
        with self.assertRaisesRegex(ValueError, "exceed DiT depth"):
            LatentDiTRepresentor(layers=(8,)).bind_model(_TinyWan())

    def test_noise_policy_selectors_are_removed_even_at_the_previous_defaults(self):
        for kwargs in (
            {"noise_timestep_range": (0, 1000)},
            {"noise_timestep_range": (0, 500)},
            {"noise_timestep_range": None},
            {"noise_flow_shift": 1.0},
            {"noise_flow_shift": 5.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                LatentDiTRepresentor(**kwargs)
        representor = LatentDiTRepresentor(layers=(0,))
        self.assertEqual(representor.feature_input_signature, ("noisy", (0., 1000.), 1.))
        self.assertFalse(hasattr(representor, "noise_timestep_range"))
        self.assertFalse(hasattr(representor, "noise_flow_shift"))

    def test_fixed_uniform_times_preserve_full_policy_values_and_rng_draws(self):
        representor = LatentDiTRepresentor(layers=(0,))
        latent = torch.empty(5, 4, 1, 1, 2)
        expected_rng = torch.Generator().manual_seed(71)
        actual_rng = torch.Generator().manual_seed(71)
        expected = 0.0 + 1000.0 * torch.rand((5, 1), generator=expected_rng)
        actual = representor._sample_noise_time(latent, actual_rng)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_rng.get_state(), expected_rng.get_state(), rtol=0, atol=0)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(((actual >= 0) & (actual < 1000)).all())

    def test_explicit_time_and_shared_noise_keep_the_input_gradient(self):
        model = _TinyWan()
        representor = LatentDiTRepresentor(layers=(0,))
        latent = torch.randn(2, 4, 1, 1, 2, requires_grad=True)
        noise = torch.randn_like(latent)
        time = torch.tensor([[250.], [750.]])
        with mock.patch.object(model, "forward_features", wraps=model.forward_features) as forward:
            output = representor.extract_latent_tokens(
                model, latent, torch.randn(2, 1, 4), requires_grad=True,
                timestep=time, feature_noise=noise,
            )
        strength = time.reshape(2, 1, 1, 1, 1) / 1000
        torch.testing.assert_close(forward.call_args.kwargs["x_B_C_T_H_W"],
                                   (1-strength)*latent + strength*noise)
        torch.testing.assert_close(forward.call_args.kwargs["timesteps_B_T"], time)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(latent.grad).all())
        self.assertGreater(latent.grad.abs().sum().item(), 0)
        for invalid in (torch.tensor([float("nan"), 500.]),
                        torch.tensor([-1., 500.]), torch.tensor([1001., 500.])):
            with self.subTest(time=invalid), self.assertRaisesRegex(ValueError, "0 <= t <= 1000"):
                representor._prepare_feature_input(model, latent, invalid, noise)

    def test_checkpoint_replay_cannot_restore_lora_in_teacher_vjp(self):
        model = _CheckpointedTinyWan()
        lora = model.proj._checkpoint_wrapped_module
        with torch.no_grad():
            lora.lora_A.fill_(0.5)
            lora.lora_B.fill_(0.75)
        representor = LatentDiTRepresentor(layers=(0,))
        representor.bind_model(model)
        latent = torch.randn(1, 4, 1, 1, 2, requires_grad=True)
        text = torch.randn(1, 1, 4)

        actual = representor.extract_latent_tokens(
            model, latent, text, requires_grad=True,
            timestep=latent.new_zeros(latent.shape[0], 1),
        )
        actual_gradient = torch.autograd.grad(actual.sum(), latent)[0]

        reference_input = latent.detach().clone().requires_grad_(True)
        flattened = reference_input.flatten(2).transpose(1, 2)
        expected = lora.base(flattened) + 1.0
        expected_gradient = torch.autograd.grad(
            expected.sum(), reference_input
        )[0]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_gradient, expected_gradient)
        self.assertTrue(model.proj._checkpoint_enabled)
        self.assertTrue(lora.lora_enabled)


def test_first_block_tap_runs_only_one_native_wan_block_and_keeps_input_vjp(monkeypatch):
    from method.representations.latent_dit import LatentDiTRepresentor
    from method.backbones.wan21 import WanModel
    from method.runtime.selective_activation_checkpoint import SACConfig, CheckpointMode
    from method.runtime import attention, rope
    # Production chooses GPU fused kernels. Use the exact CPU math attention
    # backend here to exercise the real Wan traversal and early return.
    monkeypatch.setattr(attention, "_get_sdpa_config", lambda *args:
        (0, [torch.nn.attention.SDPBackend.MATH], torch.nn.attention.sdpa_kernel))
    monkeypatch.setattr(rope, "flash_apply_rotary_emb", None)
    model=WanModel(dim=48,ffn_dim=96,freq_dim=16,text_dim=8,num_heads=4,
        num_layers=3,text_len=4,sac_config=SACConfig(mode=CheckpointMode.NONE)).requires_grad_(False)
    calls=[0,0,0];heads=[]
    for i,block in enumerate(model.blocks):
        block.register_forward_hook(lambda module,args,out,i=i:calls.__setitem__(i,calls[i]+1))
    model.head.register_forward_hook(lambda *args:heads.append(1))
    latent=torch.randn(1,16,1,4,4,requires_grad=True)
    rep=LatentDiTRepresentor(layers=(0,),feat_dim=48);rep.bind_model(model)
    features=rep.extract_latent_tokens(model,latent,torch.randn(1,4,8),requires_grad=True,
                                     timestep=latent.new_zeros(latent.shape[0],1))
    features.sum().backward()
    assert calls==[1,0,0] and not heads
    assert torch.isfinite(latent.grad).all() and latent.grad.abs().sum()>0
    assert all(p.grad is None for p in model.parameters())


if __name__ == "__main__":
    unittest.main()
