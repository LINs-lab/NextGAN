"""Fresh-batch GAN phases through the production closure factory and trainer."""
from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from method.models.nextgan import GANVideoModel
from method.training.trainer import VideoTrainer
from test_trainer_amp import _Callbacks, _Scheduler


class _PhasedGAN(torch.nn.Module):
    training_step_closures = GANVideoModel.training_step_closures
    training_iteration_microbatches = GANVideoModel.training_iteration_microbatches
    set_gradient_accumulation_steps = GANVideoModel.set_gradient_accumulation_steps
    training_optimizer_keys = GANVideoModel.training_optimizer_keys

    def __init__(self, critics=2):
        super().__init__()
        self.config = SimpleNamespace(critic_steps=critics)
        self.set_gradient_accumulation_steps(1)
        self.d = torch.nn.Parameter(torch.tensor(1.0))
        self.g = torch.nn.Parameter(torch.tensor(1.0))
        self.optimizer_dict = {
            "discriminator": torch.optim.SGD([self.d], lr=0.01),
            "net": torch.optim.SGD([self.g], lr=0.01),
        }
        self.scheduler_dict = {key: _Scheduler() for key in self.optimizer_dict}
        self.events = []
        self.preparations = []
        self.syncs = []

    def _prepare_gan_batch(self, batch, iteration, *, include_real, with_generator_graph):
        noise = torch.randn(())
        graph = with_generator_graph
        with torch.set_grad_enabled(graph):
            fake = self.g * batch["batch_id"]
        self.preparations.append((batch["batch_id"], include_real, graph, noise, fake.requires_grad))
        return (), (fake.detach(),), torch.zeros(1), SimpleNamespace(fake=fake, batch=batch)

    def _compute_discriminator_step(self, batch, iteration, *, prepared_batch):
        assert self.g.grad is None
        assert not prepared_batch.generator_state.fake.requires_grad
        self.events.append(("D", batch["batch_id"], self.d.item(), self.g.item()))
        loss = self.d.square() * batch["batch_id"] * batch.get("multiplier", 1.0)
        return {"discriminator_loss": loss.detach()}, loss, prepared_batch.generator_state

    def _compute_generator_step(self, state):
        assert self.d.grad is None
        self.events.append(("G", state.batch["batch_id"], self.d.item(), self.g.item()))
        loss = state.fake * self.d.detach()
        return {"generator_loss": loss.detach()}, loss


    def on_after_backward(self, *, optimizer_key, sync_gradients):
        self.syncs.append((optimizer_key, sync_gradients))

    def on_before_zero_grad(self, *args, **kwargs):
        pass


def _trainer(accumulation):
    trainer = VideoTrainer.__new__(VideoTrainer)
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(
        distributed_parallelism="fsdp", grad_accum_iter=accumulation,
    ))
    trainer.callbacks = _Callbacks()
    return trainer


class GANScheduleTest(unittest.TestCase):
    def test_fresh_batches_fixed_critic_and_exact_accumulated_gradient(self):
        for critics, accumulation in ((1, 1), (1, 4), (2, 4), (3, 2)):
            for amp in (False, True):
                with self.subTest(critics=critics, accumulation=accumulation, amp=amp):
                    model, trainer = _PhasedGAN(critics), _trainer(accumulation)
                    scaler = torch.amp.GradScaler("cpu", enabled=amp, init_scale=8, growth_interval=1)
                    cursor = 0
                    total = (critics + 1) * accumulation
                    scales = []
                    expected_d, expected_g = 1.0, 1.0
                    with mock.patch.object(scaler, "update", wraps=scaler.update) as update:
                        for batch_id in range(1, total + 1):
                            scales.append(scaler.get_scale())
                            output, loss, cursor = trainer.training_step(
                                model, scaler, {"batch_id": batch_id}, grad_accum_iter=cursor,
                            )
                            if batch_id % accumulation == 0:
                                batch_mean = batch_id - (accumulation - 1) / 2
                                if batch_id <= critics * accumulation:
                                    expected_d *= 1 - 0.02 * batch_mean
                                else:
                                    expected_g -= 0.01 * expected_d * batch_mean
                            self.assertAlmostEqual(model.d.item(), expected_d, places=6)
                            self.assertAlmostEqual(model.g.item(), expected_g, places=6)
                            self.assertEqual(cursor, batch_id % total)
                        self.assertEqual(update.call_count, critics + 1)
                    self.assertEqual([e[0] for e in model.events], ["D"] * (critics * accumulation) + ["G"] * accumulation)
                    self.assertEqual([e[1] for e in model.events], list(range(1, total + 1)))
                    self.assertEqual(len({e[2] for e in model.events[-accumulation:]}), 1)
                    self.assertEqual(model.scheduler_dict["discriminator"].steps, critics)
                    self.assertEqual(model.scheduler_dict["net"].steps, 1)
                    self.assertEqual([flag for _, flag in model.syncs], ([False] * (accumulation - 1) + [True]) * (critics + 1))
                    for start in range(0, total, accumulation):
                        self.assertEqual(len(set(scales[start:start + accumulation])), 1)
                    if amp:
                        self.assertEqual(scaler.get_scale(), 8 * 2 ** (critics + 1))
                    self.assertEqual(len({p[3].item() for p in model.preparations}), total)
                    for batch_id, real, graph, _, requires_grad in model.preparations:
                        self.assertEqual(real, batch_id <= critics * accumulation)
                        self.assertEqual(graph, not real)
                        self.assertEqual(requires_grad, graph)
                    self.assertEqual(set(output), {"discriminator_loss", "generator_loss"})
                    self.assertFalse(loss.requires_grad)
                    self.assertAlmostEqual(loss.item(), sum(v.item() for v in output.values()), places=5)
                    self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_amp_overflow_skips_only_affected_update_and_recovers(self):
        model, trainer = _PhasedGAN(), _trainer(2)
        scaler = torch.amp.GradScaler("cpu", init_scale=8, growth_interval=100)
        cursor = 0
        for batch_id in range(1, 7):
            _, loss, cursor = trainer.training_step(
                model, scaler,
                {"batch_id": batch_id, "multiplier": float("inf") if batch_id == 1 else 1.0},
                grad_accum_iter=cursor,
            )
        self.assertEqual(cursor, 0)
        self.assertEqual(model.scheduler_dict["discriminator"].steps, 1)
        self.assertEqual(model.scheduler_dict["net"].steps, 1)
        self.assertEqual(scaler.get_scale(), 4)
        self.assertAlmostEqual(model.d.item(), 0.93, places=6)
        self.assertAlmostEqual(model.g.item(), 1 - 0.01 * 0.93 * 5.5, places=6)
        self.assertFalse(torch.isfinite(loss))  # D failure must survive G-only final logging.

    def test_optimizer_ownership_is_validated_once_per_model(self):
        trainer = _trainer(2)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        with mock.patch.object(
            trainer, "_validate_optimizer_closure_optimizers",
            wraps=trainer._validate_optimizer_closure_optimizers,
        ) as validate:
            for model_index in range(2):
                model = _PhasedGAN()
                cursor = 0
                for batch_id in range(1, 13):
                    _, _, cursor = trainer.training_step(
                        model, scaler, {"batch_id": batch_id}, grad_accum_iter=cursor,
                    )
                self.assertEqual(cursor, 0)
                self.assertEqual(validate.call_count, model_index + 1)

    def test_cross_phase_optimizer_overlap_is_rejected_before_d(self):
        model, trainer = _PhasedGAN(), _trainer(4)
        model.optimizer_dict["net"] = torch.optim.SGD([model.d], lr=0.01)
        with self.assertRaisesRegex(ValueError, "share a parameter"):
            trainer.training_step(model, torch.amp.GradScaler("cpu", enabled=False), {"batch_id": 1})
        self.assertEqual(model.preparations, [])

    def test_missing_future_generator_optimizer_fails_before_d(self):
        model, trainer = _PhasedGAN(), _trainer(4)
        del model.optimizer_dict["net"]
        with self.assertRaisesRegex(ValueError, "unknown optimizer key"):
            trainer.training_step(model, torch.amp.GradScaler("cpu", enabled=False), {"batch_id": 1})
        self.assertEqual(model.preparations, [])

    def test_preparation_failure_does_not_change_next_phase_graph(self):
        model = _PhasedGAN()
        with mock.patch.object(model, "_prepare_gan_batch", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                next(model.training_step_closures({}, 0)).closure()
        next(model.training_step_closures({"batch_id": 1}, 0, grad_accum_iter=2)).closure()
        self.assertTrue(model.preparations[-1][-1])
        next(model.training_step_closures({"batch_id": 2}, 0)).closure()
        self.assertFalse(model.preparations[-1][-1])

    def test_complete_cycle_resume_matches_uninterrupted_updates(self):
        model, trainer = _PhasedGAN(), _trainer(2)
        scaler = torch.amp.GradScaler("cpu", init_scale=8, growth_interval=1)

        def cycle(model, trainer, scaler, start):
            cursor = 0
            for batch_id in range(start, start + 6):
                _, _, cursor = trainer.training_step(model, scaler, {"batch_id": batch_id}, grad_accum_iter=cursor)
            self.assertEqual(cursor, 0)

        cycle(model, trainer, scaler, 1)
        restored = _PhasedGAN()
        restored.load_state_dict(copy.deepcopy(model.state_dict()))
        for key in model.optimizer_dict:
            restored.optimizer_dict[key].load_state_dict(copy.deepcopy(model.optimizer_dict[key].state_dict()))
        restored_scaler = torch.amp.GradScaler("cpu")
        restored_scaler.load_state_dict(scaler.state_dict())
        cycle(model, trainer, scaler, 7)
        cycle(restored, _trainer(2), restored_scaler, 7)
        torch.testing.assert_close(model.d, restored.d)
        torch.testing.assert_close(model.g, restored.g)
        self.assertEqual(scaler.state_dict(), restored_scaler.state_dict())

    def test_train_loop_keeps_phase_across_epochs_and_saves_only_full_cycles(self):
        model, trainer = _PhasedGAN(), _trainer(2)
        trainer.config.trainer.memory_format = torch.preserve_format
        trainer.config.trainer.grad_scaler_args = {"enabled": False}
        trainer.config.trainer.run_validation = False
        trainer.config.trainer.max_iter = 1002
        trainer.config.trainer.timeout_period = 100
        trainer.config.checkpoint = SimpleNamespace(save_iter=1)
        trainer.config.optimizer = trainer.config.scheduler = None
        trainer.callbacks = mock.Mock()
        trainer.checkpointer = mock.Mock()
        trainer.checkpointer.load.return_value = 1000
        boundaries = []
        trainer.checkpointer.save.side_effect = lambda *args, **kwargs: boundaries.append(
            (kwargs["iteration"], len(model.events), all(p.grad is None for p in model.parameters()))
        )
        model.on_train_start = model.init_optimizer_scheduler = mock.Mock()
        # Five batches per epoch forces both D and G windows across exhaustion.
        class Loader:
            counter = 0
            def __iter__(self):
                for _ in range(5):
                    self.counter += 1
                    yield {"batch_id": self.counter}
        module = "method.training.trainer"
        with (
            mock.patch.object(model, "to", return_value=model),
            mock.patch(f"{module}.misc.CUDAPrefetcher", side_effect=lambda loader, **kw: iter(loader)),
            mock.patch(f"{module}.signal.alarm"),
            mock.patch(f"{module}.distributed.barrier"),
        ):
            trainer.train(model, Loader(), [])
        self.assertEqual(boundaries, [(1001, 6, True), (1002, 12, True)])
        self.assertEqual(trainer.callbacks.on_training_step_end.call_count, 2)
        self.assertEqual(model.scheduler_dict["discriminator"].steps, 4)
        self.assertEqual(model.scheduler_dict["net"].steps, 2)
        self.assertEqual([event[1] for event in model.events], list(range(1, 13)))


if __name__ == "__main__":
    unittest.main()
