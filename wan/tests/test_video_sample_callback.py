from __future__ import annotations

import unittest
import json
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from method.sampling.callbacks import (
    EarlyVideoSampleCallback,
    VideoSampleCallback,
    _cache_sampling_batch,
    _comparison_grid,
    _decode_sampling_latents,
)


class VideoSampleCallbackTest(unittest.TestCase):
    def test_default_output_directory_uses_the_shared_video_name(self):
        callback = VideoSampleCallback(every_n=100)
        self.assertEqual(callback.output_subdir, "video_samples")

    def test_early_samples_preserve_regular_schedule_without_duplicate_samples(self):
        callback = EarlyVideoSampleCallback(every_n=100, early_iterations=(10, 50, 100))
        callback.trainer = mock.Mock()
        callback.every_n_impl = mock.Mock()
        batch = {"latents": torch.zeros(1, 2), "t5_text_embeddings": torch.zeros(1, 2, 4)}
        with mock.patch("torch.distributed.barrier"), mock.patch("method.sampling.callbacks.distributed.barrier"):
            for iteration in (1, 10, 50, 100, 150, 200):
                callback.on_training_step_end(mock.Mock(), batch, {}, torch.tensor(0.0), iteration)
        self.assertEqual([call.args[-1] for call in callback.every_n_impl.call_args_list], [10, 50, 100, 200])

    def test_cache_keeps_only_first_sample_on_cpu(self) -> None:
        batch = {
            "latents": torch.randn(2, 3, 4),
            "t5_text_embeddings": torch.randn(2, 5, 6),
            "text_attention_mask": torch.ones(2, 5, dtype=torch.bool),
            "prompts": ["first", "second"],
        }

        cached = _cache_sampling_batch(batch)

        self.assertEqual(cached["latents"].shape[0], 1)
        self.assertEqual(cached["t5_text_embeddings"].shape[0], 1)
        self.assertEqual(cached["prompts"], ["first"])
        self.assertEqual(cached["latents"].device.type, "cpu")
        self.assertNotEqual(cached["latents"].data_ptr(), batch["latents"].data_ptr())

    def test_cache_requires_latents_and_embeddings(self) -> None:
        with self.assertRaisesRegex(KeyError, "t5_text_embeddings"):
            _cache_sampling_batch({"latents": torch.zeros(1)})

    def test_comparison_grid_concatenates_width(self) -> None:
        videos = [torch.full((1, 3, 2, 4, 5), float(index)) for index in range(4)]

        grid = _comparison_grid(videos)

        self.assertEqual(grid.shape, (3, 2, 4, 20))
        torch.testing.assert_close(grid[..., :5], torch.zeros(3, 2, 4, 5))
        torch.testing.assert_close(grid[..., 15:], torch.full((3, 2, 4, 5), 3.0))

    def test_callback_rejects_invalid_steps(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            VideoSampleCallback(every_n=100, sample_steps=(0, 1))
        with self.assertRaisesRegex(ValueError, "unique"):
            VideoSampleCallback(every_n=100, sample_steps=(1, 1))

    def test_sampling_steps_are_independent_of_training_rollout_cap(self):
        callback = VideoSampleCallback(every_n=100, sample_steps=(1, 2, 4))
        clean = torch.zeros(1, 3, 2, 4, 5)
        # Stand in for cached CPU tensors to exercise the callback without CUDA.
        cached = mock.Mock()
        cached.to.return_value = clean
        callback._fixed_batch = {
            "latents": cached, "t5_text_embeddings": cached,
            "prompts": ["A golden retriever runs across a grassy field."],
        }
        model = torch.nn.Module()
        model.config = SimpleNamespace(max_simulation_steps=1)
        model.tensor_kwargs = {}
        model._normalize_cached_latents = lambda value: value
        condition = mock.Mock()
        condition.edit_data_type.return_value = condition
        model._get_condition_uncondition = lambda batch: (condition, condition)
        model.sync = lambda *args: args
        model.backward_simulation = mock.Mock(return_value=(clean, None))
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch("torch.cuda.current_device", return_value=0), \
             mock.patch("torch.cuda.manual_seed"), \
             mock.patch("torch.cuda.empty_cache"), \
             mock.patch("torch.random.fork_rng", return_value=nullcontext()), \
             mock.patch("method.sampling.callbacks._decode_sampling_latents", return_value=clean), \
             mock.patch("method.sampling.callbacks.save_image_or_video"), \
             mock.patch("method.sampling.callbacks.distributed.get_rank", return_value=0):
            callback.output_dir = directory
            callback.every_n_impl(None, model, {}, {}, torch.tensor(0.0), 101)
            metadata = json.loads(next(Path(directory).glob("*.json")).read_text())
        calls = model.backward_simulation.call_args_list
        self.assertEqual([call.kwargs["n_steps"] for call in calls], [1, 2, 4])
        self.assertTrue(all(not call.kwargs["with_grad"] for call in calls))
        self.assertTrue(all(call.kwargs["initial_noise"] is calls[0].kwargs["initial_noise"] for call in calls))
        self.assertEqual(metadata["sample_steps"], [1, 2, 4])
        self.assertEqual(metadata["prompt"], callback._fixed_batch["prompts"][0])
        self.assertTrue(model.training)
        self.assertEqual(model.config.max_simulation_steps, 1)

    def test_pipeline_decode_is_collective_on_nonzero_rank(self) -> None:
        class Model:
            config = SimpleNamespace(decoder_pipeline_stages=2)

            def __init__(self) -> None:
                self.calls = 0

            def _decode(self, latents, requires_grad):
                self.calls += 1
                self.requires_grad = requires_grad
                return latents

        model = Model()
        with mock.patch(
            "method.sampling.callbacks.distributed.get_rank", return_value=1
        ):
            result = _decode_sampling_latents(model, torch.ones(1, 3, 1, 2, 2))

        self.assertIsNone(result)
        self.assertEqual(model.calls, 1)
        self.assertFalse(model.requires_grad)

    def test_single_stage_nonzero_rank_skips_local_decode(self) -> None:
        tokenizer = mock.Mock()
        model = SimpleNamespace(
            config=SimpleNamespace(decoder_pipeline_stages=1),
            tokenizer=tokenizer,
        )
        with mock.patch(
            "method.sampling.callbacks.distributed.get_rank", return_value=1
        ):
            result = _decode_sampling_latents(model, torch.ones(1))

        self.assertIsNone(result)
        tokenizer.decode.assert_not_called()

    def test_pipeline_rank_zero_uses_model_decode_without_rescaling(self) -> None:
        expected = torch.full((1, 3, 1, 2, 2), 0.25)
        model = mock.Mock()
        model.config.decoder_pipeline_stages = 2
        model._decode.return_value = expected
        with mock.patch(
            "method.sampling.callbacks.distributed.get_rank", return_value=0
        ):
            result = _decode_sampling_latents(model, torch.ones(1))

        torch.testing.assert_close(result, expected)
        model._decode.assert_called_once_with(mock.ANY, requires_grad=False)


if __name__ == "__main__":
    unittest.main()
