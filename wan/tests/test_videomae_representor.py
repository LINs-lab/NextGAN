from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from method.representations.videomae.representor import VideoMAERepresentor
from method.representations.clip import FrozenClipRepresentor
from method.representations.factory import REPRESENTOR_TYPES


class _Processor:
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(
            num_frames=2,
            image_size=4,
            patch_size=2,
            tubelet_size=1,
            hidden_size=1,
        )


class _DummyRepresentor(FrozenClipRepresentor):
    def __init__(self, *, num_frames=2, patch_size=2, feat_dim=1, clip_batch_size=0):
        super().__init__(
            model=torch.nn.Identity(),
            processor=_Processor(),
            num_frames=num_frames,
            input_size=4,
            patch_size=patch_size,
            tubelet_size=1,
            feat_dim=feat_dim,
            resize_mode="stretch",
            clip_batch_size=clip_batch_size,
        )

    def _extract_clip(self, pixels):
        b, _, t, _, _ = pixels.shape
        values = pixels.mean(dim=(1, 3, 4))
        return values.repeat_interleave(4, dim=1).reshape(b, t * 4, 1)


class VideoMAERepresentorTest(unittest.TestCase):
    def test_common_adapter_checkpoints_differentiable_input(self):
        representor = _DummyRepresentor()
        video = torch.rand(1, 3, 2, 4, 4, requires_grad=True)
        with mock.patch(
            "method.representations.clip.checkpoint", wraps=torch.utils.checkpoint.checkpoint
        ) as checkpoint_fn:
            representor.extract_tokens(video, requires_grad=True).sum().backward()

        self.assertGreater(checkpoint_fn.call_count, 0)
        self.assertIsNotNone(video.grad)
        self.assertTrue(torch.isfinite(video.grad).all())

    def test_common_adapter_skips_checkpoint_without_input_gradient(self):
        representor = _DummyRepresentor()
        video = torch.rand(1, 3, 2, 4, 4)
        with mock.patch("method.representations.clip.checkpoint") as checkpoint_fn:
            output = representor.extract_tokens(video, requires_grad=True)

        checkpoint_fn.assert_not_called()
        self.assertFalse(output.requires_grad)

    def test_common_adapter_checkpoint_matches_direct_multiple_clips(self):
        representor = _DummyRepresentor(num_frames=2, clip_batch_size=1)
        checkpoint_video = torch.rand(2, 3, 3, 4, 4, requires_grad=True)
        direct_video = checkpoint_video.detach().clone().requires_grad_(True)

        checkpoint_output = representor.extract_tokens(
            checkpoint_video, requires_grad=True
        )
        checkpoint_output.square().sum().backward()

        def direct(function, *args, **kwargs):
            del kwargs
            return function(*args)

        with mock.patch("method.representations.clip.checkpoint", side_effect=direct):
            direct_output = representor.extract_tokens(direct_video, requires_grad=True)
        direct_output.square().sum().backward()

        torch.testing.assert_close(checkpoint_output, direct_output)
        torch.testing.assert_close(checkpoint_video.grad, direct_video.grad)

    def test_videomae_v2_alias_uses_compatible_adapter(self):
        self.assertIs(REPRESENTOR_TYPES["videomae_v2"], VideoMAERepresentor)

    def test_compute_dtype_casts_frozen_model(self):
        representor = VideoMAERepresentor(
            model=_Model(),
            processor=_Processor(),
            compute_dtype="bf16",
        )

        self.assertEqual(representor.compute_dtype, torch.bfloat16)
        self.assertEqual(next(representor.model.parameters()).dtype, torch.bfloat16)
        self.assertFalse(next(representor.model.parameters()).requires_grad)

    def test_rejects_unknown_compute_dtype(self):
        with self.assertRaisesRegex(ValueError, "compute_dtype"):
            VideoMAERepresentor(
                model=_Model(),
                processor=_Processor(),
                compute_dtype="int8",
            )


if __name__ == "__main__":
    unittest.main()
