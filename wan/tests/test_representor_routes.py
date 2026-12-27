"""Keep decoder-to-feature training intact while retiring optional encoders.

Use the production factories, adapters, decoder dispatch and feature losses.
Tiny CPU backbones replace pretrained assets; this is not full Wan validation.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import DINOv3ViTConfig, DINOv3ViTModel, VideoMAEConfig, VideoMAEModel

from method.objectives.discriminator_factory import build_discriminators
from method.objectives.matcher_factory import build_matchers
from method.representations.factory import REPRESENTOR_TYPES, build_representor
from method.models.nextgan import _freeze_parameters
from method.models.representation_base import WanRepresentationModel
from method.runtime.decoder.backend import LocalTokenizerDecoderBackend


class TinyVideoBackbone(nn.Module):
    """Small injected backbone for the InternVideo and V-JEPA adapter APIs."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv3d(3, 16, (1, 4, 4), stride=(1, 4, 4))
        self.config = SimpleNamespace(
            frames_per_clip=2, crop_size=8, patch_size=4, tubelet_size=1,
            hidden_size=16,
            model_config=dict(num_frames=2, img_size=8, patch_size=4,
                              tubelet_size=1, embed_dim=16),
        )

    def extract_features(self, pixel_values):
        return self.projection(pixel_values).flatten(2).transpose(1, 2)

    def forward(self, *, pixel_values_videos, skip_predictor):
        assert skip_predictor
        tokens = self.extract_features(pixel_values_videos.permute(0, 2, 1, 3, 4))
        return SimpleNamespace(last_hidden_state=tokens)


class TinyTokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Conv3d(3, 3, 1).requires_grad_(False)

    def decode(self, latent):
        return self.decoder(latent).tanh()

    decode_differentiable = decode


def representor_config(name):
    if name == "dinov3":
        model = DINOv3ViTModel(DINOv3ViTConfig(
            image_size=8, patch_size=4, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_register_tokens=2,
        ))
    elif name == "videomae":
        model = VideoMAEModel(VideoMAEConfig(
            image_size=8, patch_size=4, num_frames=2, tubelet_size=1,
            hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2,
        ))
    else:
        model = TinyVideoBackbone()
    processor = SimpleNamespace(image_mean=(.5, .5, .5), image_std=(.5, .5, .5))
    return dict(type=name, model=model, processor=processor, clip_batch_size=1)


@pytest.mark.parametrize("name", ["internvideo_next", "dinov3", "videomae", "vjepa2"])
@pytest.mark.parametrize("method", ["tbsm", "gan"])
def test_retained_video_routes_update_generator_and_tracker_through_frozen_decoder(name, method):
    torch.manual_seed(53)
    config = dict(
        representor=representor_config(name),
        tracker=dict(hidden_dim=12, time_dim=12, depth=1, num_heads=2,
                     compute_dtype="fp32"),
        params={},
    )
    if method == "tbsm":
        config["params"] = dict(intra_weight=0., track_weight=.5)
        fields = build_matchers([config], torch.device("cpu"))
    else:
        fields = build_discriminators([config], torch.device("cpu"), loss_mode="logistic")
    field = fields[0]
    field.init_tracker(text_dim=4)
    # The native vector projection starts at zero. Exercise the input VJP of
    # a trained critic rather than testing that its initial output is zero.
    with torch.no_grad():
        nn.init.normal_(field.tracker.out_proj.weight, std=.02)
    owner = WanRepresentationModel.__new__(WanRepresentationModel)
    nn.Module.__init__(owner)
    owner.representation_module_name = "matchers"
    owner.matchers = fields
    owner.config = SimpleNamespace(decoder_pipeline_stages=1, decoder_pipeline_input_shape=None)
    owner.tokenizer = TinyTokenizer()
    owner.set_decoder_backend(LocalTokenizerDecoderBackend(owner.tokenizer))
    generator = nn.Conv3d(3, 3, 1)
    optimizer_g = torch.optim.SGD(generator.parameters(), lr=.01)
    optimizer_t = torch.optim.SGD(field.tracker.parameters(), lr=.01)
    generated = generator(torch.randn(1, 3, 3, 8, 8))
    fake, = owner._represent(generated, requires_grad=True)
    real, = owner._represent(torch.randn_like(generated), requires_grad=False)
    grid = field.representor.token_grid_shape(torch.empty(1, 3, 3, 8, 8))
    assert fake.shape == real.shape == (1, 12, 16)
    assert not real.requires_grad
    text, time = torch.randn(1, 2, 4), torch.full((1, 1), 500.)
    if method == "tbsm":
        loss_g, loss_t, _ = field.compute_loss(real, fake, real, text, time, token_grid_shape=grid)
    else:
        field.tracker.eval()
        with _freeze_parameters(field.tracker):
            loss_g = F.softplus(-field.energy(field.normalize(fake), text, time, None,
                                             token_grid_shape=grid)).mean()
        field.tracker.train()
        real_energy = field.energy(field.normalize(real), text, time, None, token_grid_shape=grid)
        fake_energy = field.energy(field.normalize(fake.detach()), text, time, None, token_grid_shape=grid)
        loss_t = (F.softplus(-real_energy) + F.softplus(fake_energy)).mean()
    before_g = generator.weight.detach().clone()
    loss_g.backward()
    assert torch.isfinite(generator.weight.grad).all() and generator.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in field.tracker.parameters())
    optimizer_g.step()
    optimizer_g.zero_grad(set_to_none=True)
    before_t = {name: p.detach().clone() for name, p in field.tracker.named_parameters()}
    loss_t.backward()
    assert all(p.grad is None for p in generator.parameters())
    assert all(torch.isfinite(p.grad).all() for p in field.tracker.parameters() if p.grad is not None)
    optimizer_t.step()
    assert not torch.equal(before_g, generator.weight)
    assert any(not torch.equal(before_t[name], p) for name, p in field.tracker.named_parameters())
    assert all(not p.requires_grad and p.grad is None for p in field.representor.parameters())
    assert all(p.grad is None for p in owner.tokenizer.parameters())


@pytest.mark.parametrize("name", ["slowfast", "rvm"])
def test_removed_representor_cannot_be_constructed(name):
    with pytest.raises(ValueError, match="Unknown representor type"):
        build_representor(dict(type=name), torch.device("cpu"))


def test_factory_requires_explicit_type_and_preserves_videomae_alias():
    with pytest.raises(ValueError, match="explicit 'type'"):
        build_representor({}, torch.device("cpu"))
    assert REPRESENTOR_TYPES["videomae"] is REPRESENTOR_TYPES["videomae_v2"]
