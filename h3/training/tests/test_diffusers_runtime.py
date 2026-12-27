"""Exercise a real H3 block stack with a small randomly initialized model."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
)

from fl2va.engine import Training
from fl2va.model import Transformer, forward_inputs
from fl2va.state import State, restore, save
from nextgan2.options import resolve_options


def fixture(device):
    layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.ones(3, dtype=torch.long), 2, 4, 4, 3, (1, 2, 2), 2, 2, 0, ("first", "last")
    )
    keys = (
        "position_ids",
        "token_tags",
        "video_indices",
        "audio_indices",
        "text_indices",
        "num_condition_video_rows",
        "num_condition_audio_rows",
    )
    batch = dict(zip(keys, layout, strict=True))
    batch.update(
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=3,
        prompt_embeds=torch.randn(1, 3, 8),
        target_video_rows=torch.randn(1, 8, 16),
        condition_video_rows=torch.randn(1, 8, 16),
        target_audio_rows=torch.randn(1, 6, 6),
        audio_loss_mask=torch.ones(1),
        sample_id="tiny",
        _diffusers_fl2va=True,
    )
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def model(device):
    torch.manual_seed(42)
    backbone = Transformer(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=32,
        in_channels=4,
        audio_in_channels=6,
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=24,
        time_embed_dim=16,
        rope_freq_dim=2,
    )
    options = resolve_options(
        dict(
            lora_rank=4,
            lora_alpha=4.0,
            feature_layers=[1],
            hidden_dim=32,
            depth=1,
            num_heads=2,
            mlp_dim=64,
            max_sequence_length=128,
            representation_noise_enabled=True,
            representation_pair_noise=True,
        )
    )
    return Training(backbone, options, device, production=False)


class DiffusersRuntime(unittest.TestCase):
    def test_placeholder_times_and_audio(self):
        batch = fixture("cpu")
        inputs = forward_inputs(
            batch,
            batch["target_video_rows"],
            batch["target_audio_rows"],
            0.8,
            0.2,
            0.3,
            modality_mode="video_only_placeholder",
        )
        times = inputs["timestep"][inputs["timestep_indices"]]
        self.assertTrue(torch.all(times[batch["video_indices"]] == 0.8))
        self.assertTrue(torch.all(times[batch["audio_indices"]] == 1))
        self.assertEqual(torch.count_nonzero(inputs["audio_hidden_states"]), 0)

    def test_base_parity_and_resume(self):
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MiniMaxH3Transformer3DModel,
        )

        with tempfile.TemporaryDirectory() as root:
            device = torch.device("cpu")
            dist.init_process_group(
                "gloo", init_method="file://" + root + "/rendezvous", rank=0, world_size=1
            )
            self.addCleanup(dist.destroy_process_group)
            torch.set_num_threads(1)
            m = model(device)
            batch = fixture(device)
            kwargs = forward_inputs(
                batch,
                batch["target_video_rows"],
                batch["target_audio_rows"],
                0.25,
                0.75,
                0.999,
                modality_mode="joint_av",
            )
            reference = MiniMaxH3Transformer3DModel.forward(m.transformer, **kwargs)
            out = m.transformer(**kwargs, adapter_mode="base")
            torch.testing.assert_close(reference.sample, out.sample)
            torch.testing.assert_close(reference.audio_sample, out.audio_sample)
            opts = m.optimizers()
            before = {k: p.clone().detach() for k, p in m.ema_params.items()}
            m.update(batch, opts, 0, device)
            self.assertTrue(any(not torch.equal(p, before[k]) for k, p in m.ema_params.items()))
            for name, parameter in m.ema_params.items():
                self.assertEqual(parameter.dtype, torch.float32)
                torch.testing.assert_close(m.ema[name], parameter, rtol=0, atol=0)
            path = Path(root) / "checkpoint"
            save(path, State(m, opts, m.ema), 1, {"data": "fixture"})
            expected = m.update(batch, opts, 1, device)
            resumed = model(device)
            next_opts = resumed.optimizers()
            self.assertEqual(restore(path, State(resumed, next_opts, resumed.ema), {"data": "fixture"}), 1)
            self.assertEqual(expected, resumed.update(batch, next_opts, 1, device))
            for key, param in m.state_dict().items():
                torch.testing.assert_close(resumed.state_dict()[key], param, rtol=0, atol=0)
            for key, param in m.ema.items():
                torch.testing.assert_close(resumed.ema[key], param, rtol=0, atol=0)
            self.assertFalse(any(key.split(".")[0] == "vforge" for key in sys.modules))
