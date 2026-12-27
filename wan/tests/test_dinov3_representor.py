from __future__ import annotations

import unittest

import torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from method.representations.dinov3.representor import DINOv3Representor
from method.representations.factory import REPRESENTOR_TYPES


class _Processor:
    image_mean = (0.485, 0.456, 0.406)
    image_std = (0.229, 0.224, 0.225)


class DINOv3RepresentorTest(unittest.TestCase):
    def _representor(self) -> DINOv3Representor:
        config = DINOv3ViTConfig(
            image_size=32,
            patch_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_register_tokens=2,
        )
        return DINOv3Representor(
            model=DINOv3ViTModel(config),
            processor=_Processor(),
            clip_batch_size=2,
        )

    def test_factory_registration(self) -> None:
        self.assertIs(REPRESENTOR_TYPES["dinov3"], DINOv3Representor)

    def test_frame_tokens_and_grid(self) -> None:
        representor = self._representor()
        video = torch.rand(2, 3, 3, 24, 40)
        tokens = representor.extract_tokens(video, requires_grad=False)
        self.assertEqual(tokens.shape, (2, 12, 32))
        self.assertEqual(representor.token_grid_shape(video), (3, 2, 2))

    def test_input_gradient_through_frozen_model(self) -> None:
        representor = self._representor()
        video = torch.rand(1, 3, 2, 32, 32, requires_grad=True)
        representor.extract_tokens(video, requires_grad=True).sum().backward()
        self.assertIsNotNone(video.grad)
        self.assertTrue(all(not p.requires_grad for p in representor.parameters()))


if __name__ == "__main__":
    unittest.main()
