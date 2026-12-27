from __future__ import annotations

import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from method.training.callbacks.grad_clip import GradClip
from method.runtime.optimizer_step import prepare_optimizer_step


class _Model(nn.Module):
    def __init__(self, *, grad_clip: bool = True) -> None:
        super().__init__()
        self.discriminator = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.generator = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.config = SimpleNamespace(grad_clip=grad_clip)


class GradClipTest(unittest.TestCase):
    def _callback(self, *, clip_norm: float = 5.0, force_finite: bool = False):
        callback = GradClip(clip_norm=clip_norm, force_finite=force_finite)
        callback.config = SimpleNamespace(
            trainer=SimpleNamespace(logging_iter=10)
        )
        return callback

    def test_clips_only_parameters_owned_by_current_optimizer(self) -> None:
        model = _Model()
        model.discriminator.grad = torch.tensor([6.0, 8.0])
        model.generator.grad = torch.tensor([9.0, 12.0])
        optimizer = torch.optim.SGD([model.discriminator], lr=0.1)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        callback = self._callback()
        callback.on_training_step_start(model, {}, iteration=1)

        with mock.patch.object(
            scaler,
            "unscale_",
            wraps=scaler.unscale_,
        ) as unscale:
            callback.on_before_optimizer_step(
                model,
                optimizer,
                scheduler=None,
                grad_scaler=scaler,
                iteration=1,
            )

        unscale.assert_called_once_with(optimizer)
        torch.testing.assert_close(
            model.discriminator.grad,
            torch.tensor([3.0, 4.0]),
        )
        torch.testing.assert_close(
            model.generator.grad,
            torch.tensor([9.0, 12.0]),
        )
        self.assertEqual(callback.video_mag_log["optimizer"].iter_count, 1)

    def test_trainer_step_clips_without_callback(self) -> None:
        model = _Model()
        model.discriminator.grad = torch.tensor([6.0, 8.0])
        model.generator.grad = torch.tensor([9.0, 12.0])
        optimizer = torch.optim.SGD([model.discriminator], lr=0.1)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        trainer_config = SimpleNamespace(
            grad_clip_enabled=True,
            grad_clip_norm=5.0,
            grad_clip_error_if_nonfinite=True,
        )

        total_norm = prepare_optimizer_step(trainer_config, optimizer, scaler)

        torch.testing.assert_close(total_norm, torch.tensor(10.0))
        torch.testing.assert_close(
            model.discriminator.grad,
            torch.tensor([3.0, 4.0]),
        )
        torch.testing.assert_close(
            model.generator.grad,
            torch.tensor([9.0, 12.0]),
        )

    def test_callback_does_not_clip_twice_after_trainer_step(self) -> None:
        model = _Model()
        model.discriminator.grad = torch.tensor([6.0, 8.0])
        optimizer = torch.optim.SGD([model.discriminator], lr=0.1)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        prepare_optimizer_step(
            SimpleNamespace(
                grad_clip_enabled=True,
                grad_clip_norm=5.0,
                grad_clip_error_if_nonfinite=True,
            ),
            optimizer,
            scaler,
        )
        clipped = model.discriminator.grad.clone()
        callback = self._callback(clip_norm=1.0)
        callback.on_training_step_start(model, {}, iteration=1)

        callback.on_before_optimizer_step(
            model,
            optimizer,
            scheduler=None,
            grad_scaler=scaler,
            iteration=1,
        )

        torch.testing.assert_close(model.discriminator.grad, clipped)
        self.assertEqual(callback.video_mag_log["optimizer"].get_stat(), 10.0)

    def test_duplicate_optimizer_parameter_is_clipped_once(self) -> None:
        model = _Model()
        model.discriminator.grad = torch.tensor([6.0, 8.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            optimizer = torch.optim.SGD(
                [model.discriminator, model.discriminator], lr=0.1
            )
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        callback = self._callback()
        callback.on_training_step_start(model, {}, iteration=1)

        callback.on_before_optimizer_step(
            model,
            optimizer,
            scheduler=None,
            grad_scaler=scaler,
            iteration=1,
        )

        torch.testing.assert_close(
            model.discriminator.grad,
            torch.tensor([3.0, 4.0]),
        )

    def test_force_finite_does_not_touch_other_optimizer_gradients(self) -> None:
        model = _Model()
        model.discriminator.grad = torch.tensor([float("inf"), 1.0])
        model.generator.grad = torch.tensor([float("inf"), 2.0])
        optimizer = torch.optim.SGD([model.discriminator], lr=0.1)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        callback = self._callback(force_finite=True)
        callback.on_training_step_start(model, {}, iteration=1)

        callback.on_before_optimizer_step(
            model,
            optimizer,
            scheduler=None,
            grad_scaler=scaler,
            iteration=1,
        )

        self.assertTrue(torch.isfinite(model.discriminator.grad).all())
        self.assertTrue(torch.isinf(model.generator.grad[0]))

    def test_force_finite_preserves_finite_update_with_enabled_scaler(self) -> None:
        model = _Model()
        optimizer = torch.optim.SGD([model.discriminator], lr=0.1)
        scaler = torch.amp.GradScaler(
            "cpu",
            enabled=True,
            init_scale=8.0,
            growth_interval=100,
        )
        callback = self._callback(clip_norm=1.0e9, force_finite=True)
        callback.on_training_step_start(model, {}, iteration=1)

        loss = (
            model.discriminator[0] * torch.tensor(float("inf"))
            + model.discriminator[1] * 2.0
        )
        scaler.scale(loss).backward()

        with mock.patch.object(
            optimizer,
            "step",
            wraps=optimizer.step,
        ) as optimizer_step:
            callback.on_before_optimizer_step(
                model,
                optimizer,
                scheduler=None,
                grad_scaler=scaler,
                iteration=1,
            )
            scaler.step(optimizer)
            scaler.update()

        self.assertEqual(optimizer_step.call_count, 1)
        torch.testing.assert_close(
            model.discriminator,
            torch.tensor([1.0, 0.8]),
        )
        self.assertEqual(scaler.get_scale(), 8.0)

    def test_model_config_can_disable_clipping(self) -> None:
        model = _Model(grad_clip=False)
        model.discriminator.grad = torch.tensor([6.0, 8.0])
        optimizer = torch.optim.SGD([model.discriminator], lr=0.1)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        callback = self._callback()
        callback.on_training_step_start(model, {}, iteration=1)

        callback.on_before_optimizer_step(
            model,
            optimizer,
            scheduler=None,
            grad_scaler=scaler,
            iteration=1,
        )

        torch.testing.assert_close(
            model.discriminator.grad,
            torch.tensor([6.0, 8.0]),
        )

    def test_named_optimizer_norms_are_logged_once_per_training_step(self) -> None:
        model = _Model()
        discriminator_optimizer = torch.optim.SGD([model.discriminator], lr=0.1)
        generator_optimizer = torch.optim.SGD([model.generator], lr=0.1)
        model.optimizer_dict = {
            "discriminator": discriminator_optimizer,
            "net": generator_optimizer,
        }
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        callback = self._callback(clip_norm=1.0e9)
        callback.on_training_step_start(model, {}, iteration=10)

        model.discriminator.grad = torch.tensor([3.0, 4.0])
        callback.on_before_optimizer_step(
            model,
            discriminator_optimizer,
            scheduler=None,
            grad_scaler=scaler,
            iteration=10,
        )
        model.generator.grad = torch.tensor([6.0, 8.0])
        callback.on_before_optimizer_step(
            model,
            generator_optimizer,
            scheduler=None,
            grad_scaler=scaler,
            iteration=10,
        )

        with mock.patch("method.training.callbacks.grad_clip.wandb") as wandb_mod:
            wandb_mod.run = object()
            callback.on_training_step_end(
                model,
                data_batch={},
                output_batch={},
                loss=torch.tensor(0.0),
                iteration=10,
            )

        wandb_mod.log.assert_called_once_with(
            {
                "clip_grad_norm/video/discriminator": 5.0,
                "clip_grad_norm/video/net": 10.0,
                "iteration": 10,
            },
            step=10,
        )
        self.assertEqual(callback.video_mag_log["discriminator"].iter_count, 0)
        self.assertEqual(callback.video_mag_log["net"].iter_count, 0)

    def test_single_optimizer_keeps_legacy_log_key(self) -> None:
        model = _Model()
        optimizer = torch.optim.SGD([model.discriminator], lr=0.1)
        model.optimizer_dict = {"net": optimizer}
        model.discriminator.grad = torch.tensor([3.0, 4.0])
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        callback = self._callback(clip_norm=1.0e9)
        callback.on_training_step_start(model, {}, iteration=10)
        callback.on_before_optimizer_step(
            model,
            optimizer,
            scheduler=None,
            grad_scaler=scaler,
            iteration=10,
        )

        with mock.patch("method.training.callbacks.grad_clip.wandb") as wandb_mod:
            wandb_mod.run = object()
            callback.on_training_step_end(
                model,
                data_batch={},
                output_batch={},
                loss=torch.tensor(0.0),
                iteration=10,
            )

        wandb_mod.log.assert_called_once_with(
            {
                "clip_grad_norm/video/net": 5.0,
                "clip_grad_norm/video": 5.0,
                "iteration": 10,
            },
            step=10,
        )

    def test_does_not_log_on_optimizer_step(self) -> None:
        model = _Model()
        optimizer = torch.optim.SGD([model.discriminator], lr=0.1)
        model.discriminator.grad = torch.tensor([3.0, 4.0])
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        callback = self._callback()
        callback.on_training_step_start(model, {}, iteration=0)

        with mock.patch("method.training.callbacks.grad_clip.wandb") as wandb_mod:
            wandb_mod.run = object()
            callback.on_before_optimizer_step(
                model,
                optimizer,
                scheduler=None,
                grad_scaler=scaler,
                iteration=0,
            )
            wandb_mod.log.assert_not_called()


if __name__ == "__main__":
    unittest.main()
