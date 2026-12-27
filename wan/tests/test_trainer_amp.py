from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

from third_party.imaginaire.utils import distributed as imaginaire_distributed
from method.training.trainer import (
    VideoTrainer,
    OptimizerClosure,
    TrainingClosure,
)


class _Callbacks:
    def __init__(self) -> None:
        self.before_zero_grad_calls = []

    def on_before_optimizer_step(self, *args, **kwargs) -> None:
        pass

    def on_before_forward(self, *args, **kwargs) -> None:
        pass

    def on_after_forward(self, *args, **kwargs) -> None:
        pass

    def on_before_backward(self, *args, **kwargs) -> None:
        pass

    def on_after_backward(self, *args, **kwargs) -> None:
        pass

    def on_before_zero_grad(
        self, model, optimizer, scheduler, iteration
    ) -> None:
        self.before_zero_grad_calls.append(
            (model, optimizer, scheduler, iteration)
        )


class _Scheduler:
    def __init__(self) -> None:
        self.steps = 0

    def step(self) -> None:
        self.steps += 1


class _Model(torch.nn.Module):
    def __init__(self, optimizers, schedulers) -> None:
        super().__init__()
        self._optimizers = optimizers
        self._schedulers = schedulers
        self.before_zero_grad_calls = []
        self.after_backward_optimizer_keys = []
        self.after_backward_sync_flags = []

    def get_optimizers(self, iteration):
        return self._optimizers

    def get_lr_schedulers(self, iteration):
        return self._schedulers

    def on_before_zero_grad(self, optimizer, scheduler, iteration) -> None:
        self.before_zero_grad_calls.append((optimizer, scheduler, iteration))

    def on_after_backward(self, optimizer_key=None, sync_gradients=True) -> None:
        self.after_backward_optimizer_keys.append(optimizer_key)
        self.after_backward_sync_flags.append(sync_gradients)


class _AccumulatingGANModel(_Model):
    def __init__(self) -> None:
        super().__init__([], [])
        self.discriminator_parameter = torch.nn.Parameter(torch.tensor(1.0))
        self.generator_parameter = torch.nn.Parameter(torch.tensor(1.0))
        self.discriminator_batches = []
        self.generator_batches = []

    def training_step_closures(self, data_batch, iteration, *, grad_accum_iter=0):
        del iteration

        def discriminator_closure():
            self.discriminator_batches.append(data_batch["batch_id"])
            return {}, self.discriminator_parameter.square()

        def generator_closure():
            self.generator_batches.append(data_batch["batch_id"])
            return {}, self.generator_parameter.square()

        yield OptimizerClosure(
            name="discriminator",
            closure=discriminator_closure,
            optimizer_key="discriminator",
        )
        yield OptimizerClosure(
            name="discriminator",
            closure=discriminator_closure,
            optimizer_key="discriminator",
        )
        yield OptimizerClosure(
            name="generator",
            closure=generator_closure,
            optimizer_key="net",
        )


class _DDPWrapper(torch.nn.Module):
    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self.module = module
        self.forward_calls = 0

    def forward(self):
        self.forward_calls += 1
        return self.module()


class _FakeFSDPModule(torch.nn.Module):
    def __init__(self, child: torch.nn.Module | None = None) -> None:
        super().__init__()
        if child is not None:
            self.child = child
        self.sync_calls = []

    def set_requires_gradient_sync(self, enabled, *, recurse=True) -> None:
        self.sync_calls.append((enabled, recurse))
        if recurse:
            for child in self.children():
                if isinstance(child, _FakeFSDPModule):
                    child.set_requires_gradient_sync(enabled, recurse=True)


class _TrainingClosureModel(_Model):
    def __init__(self) -> None:
        super().__init__([], [])
        self.parameter = torch.nn.Parameter(torch.tensor(1.0))
        self._optimizers = [torch.optim.SGD([self.parameter], lr=0.25)]
        self._schedulers = [_Scheduler()]
        self.closure_calls = 0

    def training_step_closures(self, data_batch, iteration, *, grad_accum_iter=0):
        del iteration

        def closure():
            self.closure_calls += 1
            scale = data_batch.get("scale")
            loss = (
                self.parameter.square()
                if scale is None
                else self.parameter * scale
            )
            return {}, loss

        yield TrainingClosure("training", closure, sync_backward=True)


class MultiOptimizerGradScalerTest(unittest.TestCase):

    def test_sync_grad_controls_outermost_fsdp_submodule(self) -> None:
        nested = _FakeFSDPModule()
        root = _FakeFSDPModule(nested)
        model = torch.nn.Module()
        model.net = root

        with mock.patch.object(
            imaginaire_distributed, "FSDPModule", _FakeFSDPModule
        ):
            with imaginaire_distributed.ddp_sync_grad(model, enabled=False):
                self.assertEqual(root.sync_calls, [(False, True)])
                self.assertEqual(nested.sync_calls, [(False, True)])

        self.assertEqual(root.sync_calls, [(False, True), (True, True)])
        self.assertEqual(nested.sync_calls, [(False, True), (True, True)])

    @unittest.skipUnless(
        int(os.environ.get("WORLD_SIZE", "1")) > 1,
        "requires a multi-process torchrun",
    )
    def test_real_ddp_training_closure_synchronizes_gradients(self) -> None:
        initialized_here = not dist.is_initialized()
        if initialized_here:
            dist.init_process_group("gloo")
        try:
            rank = dist.get_rank()
            model = _TrainingClosureModel()
            wrapper = imaginaire_distributed.DistributedDataParallel(model)
            trainer = VideoTrainer.__new__(VideoTrainer)
            trainer.config = SimpleNamespace(
                trainer=SimpleNamespace(
                    distributed_parallelism="ddp",
                    grad_accum_iter=1,
                )
            )
            trainer.callbacks = _Callbacks()
            scaler = torch.amp.GradScaler("cpu", enabled=False)

            trainer.training_step(
                wrapper,
                scaler,
                {"scale": model.parameter.new_tensor(float(rank + 1))},
                iteration=0,
                grad_accum_iter=0,
            )

            values = [torch.zeros_like(model.parameter) for _ in range(dist.get_world_size())]
            dist.all_gather(values, model.parameter.detach())
            for value in values:
                torch.testing.assert_close(value, torch.tensor(0.625))
        finally:
            if initialized_here:
                dist.destroy_process_group()

    def test_reporting_reuses_backward_loss_sum_without_changing_updates(self) -> None:
        for vector in (False, True):
            for closure_count in (1, 2):
                for dtype in (torch.float32, torch.float64):
                    with self.subTest(vector=vector, closures=closure_count, dtype=dtype):
                        self._check_loss_reporting(vector, closure_count, dtype)

    def test_scalar_parameter_losses_report_values_before_optimizer_update(self) -> None:
        for optimizer_specific in (False, True):
            for use_view in (False, True):
                with self.subTest(optimizer_specific=optimizer_specific, use_view=use_view):
                    model = _TrainingClosureModel()
                    model.optimizer_dict = {"net": model._optimizers[0]}
                    model.scheduler_dict = {"net": model._schedulers[0]}
                    trainer = VideoTrainer.__new__(VideoTrainer)
                    trainer.config = SimpleNamespace(trainer=SimpleNamespace(
                        distributed_parallelism="fsdp", grad_accum_iter=1,
                    ))
                    trainer.callbacks = _Callbacks()
                    scaler = torch.amp.GradScaler("cpu", enabled=False)

                    def factory(data_batch, iteration, *, grad_accum_iter=0):
                        def closure():
                            loss = model.parameter.view(()) if use_view else model.parameter
                            return {}, loss

                        if optimizer_specific:
                            yield OptimizerClosure("linear", closure, optimizer_key="net")
                        else:
                            yield TrainingClosure("linear", closure, sync_backward=True)

                    model.training_step_closures = factory
                    _, reported_loss, cursor = trainer.training_step(model, scaler, {})

                    torch.testing.assert_close(reported_loss, torch.tensor(1.0), rtol=0, atol=0)
                    torch.testing.assert_close(model.parameter, torch.tensor(0.75), rtol=0, atol=0)
                    self.assertFalse(reported_loss.requires_grad)
                    self.assertEqual(cursor, 0)

    def _check_loss_reporting(self, vector, closure_count, dtype) -> None:
        model = _TrainingClosureModel().to(dtype=dtype)
        reference = torch.nn.Parameter(model.parameter.detach().clone())
        reference_optimizer = torch.optim.SGD([reference], lr=0.25)
        trainer = VideoTrainer.__new__(VideoTrainer)
        trainer.config = SimpleNamespace(trainer=SimpleNamespace(
            distributed_parallelism="fsdp", grad_accum_iter=2,
        ))
        trainer.callbacks = _Callbacks()
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        emitted_losses = []
        coefficients = torch.tensor([1.0, 2.0, 3.0] if vector else 2.0, dtype=dtype)

        def factory(data_batch, iteration, *, grad_accum_iter=0):
            for index in range(closure_count):
                def closure(index=index):
                    value = model.parameter.square() * coefficients * (index + 1) * data_batch["scale"]
                    emitted_losses.append(value)
                    return {}, value
                yield TrainingClosure(str(index), closure, sync_backward=True)

        model.training_step_closures = factory
        cursor = 0
        for microbatch in range(2):
            expected_losses = [
                reference.square() * coefficients * (index + 1) * (microbatch + 1)
                for index in range(closure_count)
            ]
            expected_report = torch.stack([value.detach().sum().float() for value in expected_losses]).sum()
            for value in expected_losses:
                (value.sum() / 2).backward()
            sum_inputs = []
            original_sum = torch.Tensor.sum

            def record_sum(tensor, *args, **kwargs):
                sum_inputs.append(tensor)
                return original_sum(tensor, *args, **kwargs)

            emitted_losses.clear()
            with mock.patch.object(torch.Tensor, "sum", record_sum):
                _, actual_report, cursor = trainer.training_step(
                    model, scaler, {"scale": microbatch + 1}, iteration=0, grad_accum_iter=cursor,
                )
            for value in emitted_losses:
                # Scalar objectives need no reduction; vector objectives are
                # reduced once and reused for backward and reporting.
                self.assertEqual(sum(t.data_ptr() == value.data_ptr() for t in sum_inputs), int(vector))
            torch.testing.assert_close(actual_report, expected_report, rtol=0, atol=0)
            self.assertFalse(actual_report.requires_grad)
            self.assertEqual(actual_report.dtype, torch.float32)
        reference_optimizer.step()
        self.assertEqual(cursor, 0)
        torch.testing.assert_close(model.parameter, reference, rtol=0, atol=0)

    def test_closure_protocol_passes_cursor_after_factory_replacement(self) -> None:
        from types import MethodType

        model = _TrainingClosureModel()
        trainer = VideoTrainer.__new__(VideoTrainer)
        trainer.config = SimpleNamespace(trainer=SimpleNamespace(
            distributed_parallelism="fsdp", grad_accum_iter=2,
        ))
        trainer.callbacks = _Callbacks()
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        original_factory = model.training_step_closures
        cursors = []

        def with_cursor(self, data_batch, iteration, *, grad_accum_iter=0):
            cursors.append(grad_accum_iter)
            return original_factory(data_batch, iteration, grad_accum_iter=grad_accum_iter)

        for iteration in range(2):
            if iteration == 1:
                model.training_step_closures = MethodType(with_cursor, model)
            cursor = 0
            for _ in range(2):
                _, _, cursor = trainer.training_step(
                    model, scaler, {}, iteration=iteration, grad_accum_iter=cursor,
                )
            self.assertEqual(cursor, 0)
        self.assertEqual(cursors, [0, 1])
        self.assertEqual(model.closure_calls, 4)
        torch.testing.assert_close(model.parameter, torch.tensor(0.25))

    def test_training_closure_forward_runs_through_ddp_wrapper(self) -> None:
        model = _TrainingClosureModel()
        wrapper = _DDPWrapper(model)
        trainer = VideoTrainer.__new__(VideoTrainer)
        trainer.config = SimpleNamespace(
            trainer=SimpleNamespace(
                distributed_parallelism="ddp",
                grad_accum_iter=1,
            )
        )
        trainer.callbacks = _Callbacks()
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        _, _, grad_accum_iter = trainer.training_step(
            wrapper,
            scaler,
            {},
            iteration=0,
            grad_accum_iter=0,
        )

        self.assertEqual(grad_accum_iter, 0)
        self.assertEqual(wrapper.forward_calls, 1)
        self.assertEqual(model.closure_calls, 1)
        torch.testing.assert_close(model.parameter, torch.tensor(0.5))

    def test_optimizer_closures_reject_ddp_before_any_forward(self) -> None:
        model = _AccumulatingGANModel()
        wrapper = _DDPWrapper(model)
        trainer = VideoTrainer.__new__(VideoTrainer)
        trainer.config = SimpleNamespace(
            trainer=SimpleNamespace(
                distributed_parallelism="ddp",
                grad_accum_iter=2,
            )
        )
        trainer.callbacks = _Callbacks()
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        with self.assertRaisesRegex(ValueError, "require FSDP"):
            trainer.training_step(
                wrapper,
                scaler,
                {"batch_id": 1},
                iteration=0,
                grad_accum_iter=0,
            )

        self.assertEqual(model.discriminator_batches, [])
        self.assertEqual(model.generator_batches, [])

    def test_direct_optimizer_closures_ignore_accumulation_setting(self) -> None:
        model = _AccumulatingGANModel()
        discriminator_optimizer = torch.optim.SGD(
            [model.discriminator_parameter], lr=0.25
        )
        generator_optimizer = torch.optim.SGD(
            [model.generator_parameter], lr=0.25
        )
        model.optimizer_dict = {
            "discriminator": discriminator_optimizer,
            "net": generator_optimizer,
        }
        model.scheduler_dict = {
            "discriminator": _Scheduler(),
            "net": _Scheduler(),
        }
        trainer = VideoTrainer.__new__(VideoTrainer)
        trainer.config = SimpleNamespace(
            trainer=SimpleNamespace(
                distributed_parallelism="fsdp",
                grad_accum_iter=3,
            )
        )
        trainer.callbacks = _Callbacks()
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        with mock.patch.object(
            discriminator_optimizer,
            "step",
            wraps=discriminator_optimizer.step,
        ) as discriminator_step:
            trainer.training_step(
                model,
                scaler,
                {"batch_id": 1},
                iteration=0,
                grad_accum_iter=0,
            )

        self.assertEqual(discriminator_step.call_count, 2)
        self.assertEqual(
            model.after_backward_optimizer_keys,
            ["discriminator", "discriminator", "net"],
        )

    def test_missing_optimizer_key_fails_before_any_forward_or_step(self) -> None:
        model = _AccumulatingGANModel()
        discriminator_optimizer = torch.optim.SGD(
            [model.discriminator_parameter], lr=0.25
        )
        model.optimizer_dict = {"discriminator": discriminator_optimizer}
        model.scheduler_dict = {"discriminator": _Scheduler()}
        trainer = VideoTrainer.__new__(VideoTrainer)
        trainer.config = SimpleNamespace(
            trainer=SimpleNamespace(
                distributed_parallelism="fsdp",
                grad_accum_iter=4,
            )
        )
        trainer.callbacks = _Callbacks()
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        with (
            mock.patch.object(
                discriminator_optimizer,
                "step",
                wraps=discriminator_optimizer.step,
            ) as discriminator_step,
            self.assertRaisesRegex(ValueError, "unknown optimizer key 'net'"),
        ):
            trainer.training_step(
                model,
                scaler,
                {"batch_id": 1},
                iteration=0,
                grad_accum_iter=0,
            )

        self.assertEqual(model.discriminator_batches, [])
        self.assertEqual(model.generator_batches, [])
        self.assertEqual(discriminator_step.call_count, 0)

    def test_overlapping_optimizer_parameters_fail_before_any_forward(self) -> None:
        model = _AccumulatingGANModel()
        model.optimizer_dict = {
            "discriminator": torch.optim.SGD(
                [model.discriminator_parameter], lr=0.25
            ),
            "net": torch.optim.SGD(
                [model.discriminator_parameter], lr=0.25
            ),
        }
        model.scheduler_dict = {
            "discriminator": _Scheduler(),
            "net": _Scheduler(),
        }
        trainer = VideoTrainer.__new__(VideoTrainer)
        trainer.config = SimpleNamespace(
            trainer=SimpleNamespace(
                distributed_parallelism="fsdp",
                grad_accum_iter=2,
            )
        )
        trainer.callbacks = _Callbacks()
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        with self.assertRaisesRegex(ValueError, "share a parameter"):
            trainer.training_step(
                model,
                scaler,
                {"batch_id": 1},
                iteration=0,
                grad_accum_iter=0,
            )

        self.assertEqual(model.discriminator_batches, [])
        self.assertEqual(model.generator_batches, [])

    def test_discriminator_and_generator_steps_use_each_input_batch(
        self,
    ) -> None:
        model = _AccumulatingGANModel()
        discriminator_optimizer = torch.optim.SGD(
            [model.discriminator_parameter], lr=0.25
        )
        generator_optimizer = torch.optim.SGD(
            [model.generator_parameter], lr=0.25
        )
        discriminator_scheduler = _Scheduler()
        generator_scheduler = _Scheduler()
        model.optimizer_dict = {
            "discriminator": discriminator_optimizer,
            "net": generator_optimizer,
        }
        model.scheduler_dict = {
            "discriminator": discriminator_scheduler,
            "net": generator_scheduler,
        }
        trainer = VideoTrainer.__new__(VideoTrainer)
        trainer.config = SimpleNamespace(
            trainer=SimpleNamespace(
                distributed_parallelism="fsdp",
                grad_accum_iter=4,
            )
        )
        trainer.callbacks = _Callbacks()
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        with (
            mock.patch.object(
                discriminator_optimizer,
                "step",
                wraps=discriminator_optimizer.step,
            ) as discriminator_step,
            mock.patch.object(
                generator_optimizer,
                "step",
                wraps=generator_optimizer.step,
            ) as generator_step,
        ):
            grad_accum_iter = 0
            expected_d_steps = (2, 4, 6, 8)
            expected_g_steps = (1, 2, 3, 4)
            for batch_id in range(1, 5):
                _, _, grad_accum_iter = trainer.training_step(
                    model,
                    scaler,
                    {"batch_id": batch_id},
                    iteration=0,
                    grad_accum_iter=grad_accum_iter,
                )
                self.assertEqual(
                    discriminator_step.call_count,
                    expected_d_steps[batch_id - 1],
                )
                self.assertEqual(
                    generator_step.call_count,
                    expected_g_steps[batch_id - 1],
                )

        self.assertEqual(grad_accum_iter, 0)
        self.assertEqual(discriminator_step.call_count, 8)
        self.assertEqual(generator_step.call_count, 4)
        self.assertEqual(model.discriminator_batches, [1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual(model.generator_batches, [1, 2, 3, 4])
        self.assertEqual(discriminator_scheduler.steps, 8)
        self.assertEqual(generator_scheduler.steps, 4)

    def test_selected_optimizer_step_is_immediate_and_isolated(self) -> None:
        first = torch.nn.Parameter(torch.tensor(1.0))
        second = torch.nn.Parameter(torch.tensor(1.0))
        first_optimizer = torch.optim.SGD([first], lr=1.0)
        second_optimizer = torch.optim.SGD([second], lr=1.0)
        first_scheduler = _Scheduler()
        second_scheduler = _Scheduler()
        model = _Model([], [])
        model.optimizer_dict = {
            "discriminator": first_optimizer,
            "net": second_optimizer,
        }
        model.scheduler_dict = {
            "discriminator": first_scheduler,
            "net": second_scheduler,
        }
        trainer = VideoTrainer.__new__(VideoTrainer)
        trainer.callbacks = _Callbacks()
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        first.backward()
        trainer._step_optimizer_key(
            model,
            model,
            scaler,
            "discriminator",
            iteration=0,
        )

        torch.testing.assert_close(first, torch.tensor(0.0))
        torch.testing.assert_close(second, torch.tensor(1.0))
        self.assertEqual(first_scheduler.steps, 1)
        self.assertEqual(second_scheduler.steps, 0)

    def test_scale_is_updated_after_every_optimizer_steps(self) -> None:
        first = torch.nn.Parameter(torch.tensor(1.0))
        second = torch.nn.Parameter(torch.tensor(1.0))
        optimizers = [
            torch.optim.SGD([first], lr=1.0),
            torch.optim.SGD([second], lr=1.0),
        ]
        schedulers = [_Scheduler(), _Scheduler()]
        model = _Model(optimizers, schedulers)
        trainer = VideoTrainer.__new__(VideoTrainer)
        callbacks = _Callbacks()
        trainer.callbacks = callbacks
        scaler = torch.amp.GradScaler(
            "cpu", init_scale=8.0, growth_factor=2.0, growth_interval=1
        )

        scaler.scale(first + second).backward()
        trainer._step_optimizers(model, model, scaler, iteration=0)

        torch.testing.assert_close(first, torch.tensor(0.0))
        torch.testing.assert_close(second, torch.tensor(0.0))
        self.assertEqual(scaler.get_scale(), 16.0)
        self.assertEqual([scheduler.steps for scheduler in schedulers], [1, 1])
        self.assertEqual(len(model.before_zero_grad_calls), 2)
        self.assertEqual(len(callbacks.before_zero_grad_calls), 2)

    def test_partial_overflow_only_advances_successful_optimizer(self) -> None:
        first = torch.nn.Parameter(torch.tensor(1.0))
        second = torch.nn.Parameter(torch.tensor(1.0))
        optimizers = [
            torch.optim.SGD([first], lr=1.0),
            torch.optim.SGD([second], lr=1.0),
        ]
        schedulers = [_Scheduler(), _Scheduler()]
        model = _Model(optimizers, schedulers)
        trainer = VideoTrainer.__new__(VideoTrainer)
        callbacks = _Callbacks()
        trainer.callbacks = callbacks
        scaler = torch.amp.GradScaler("cpu", init_scale=8.0)

        scaler.scale(first * torch.tensor(float("inf")) + second).backward()
        trainer._step_optimizers(model, model, scaler, iteration=3)

        torch.testing.assert_close(first, torch.tensor(1.0))
        torch.testing.assert_close(second, torch.tensor(0.0))
        self.assertEqual(scaler.get_scale(), 4.0)
        self.assertEqual([scheduler.steps for scheduler in schedulers], [0, 1])
        self.assertEqual(
            model.before_zero_grad_calls,
            [(optimizers[1], schedulers[1], 3)],
        )
        self.assertEqual(
            callbacks.before_zero_grad_calls,
            [(model, optimizers[1], schedulers[1], 3)],
        )

    def test_all_overflow_does_not_advance_schedulers(self) -> None:
        first = torch.nn.Parameter(torch.tensor(1.0))
        second = torch.nn.Parameter(torch.tensor(1.0))
        optimizers = [
            torch.optim.SGD([first], lr=1.0),
            torch.optim.SGD([second], lr=1.0),
        ]
        schedulers = [_Scheduler(), _Scheduler()]
        model = _Model(optimizers, schedulers)
        trainer = VideoTrainer.__new__(VideoTrainer)
        callbacks = _Callbacks()
        trainer.callbacks = callbacks
        scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
        inf = torch.tensor(float("inf"))

        scaler.scale(first * inf + second * inf).backward()
        trainer._step_optimizers(model, model, scaler, iteration=5)

        torch.testing.assert_close(first, torch.tensor(1.0))
        torch.testing.assert_close(second, torch.tensor(1.0))
        self.assertEqual(scaler.get_scale(), 4.0)
        self.assertEqual([scheduler.steps for scheduler in schedulers], [0, 0])
        self.assertEqual(model.before_zero_grad_calls, [])
        self.assertEqual(callbacks.before_zero_grad_calls, [])


if __name__ == "__main__":
    unittest.main()
