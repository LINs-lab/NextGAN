# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import os
import signal
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

import torch
import torch.distributed as dist
import torch.utils.data

try:
    from megatron.core import parallel_state

    USE_MEGATRON = True
except ImportError:
    USE_MEGATRON = False


from third_party.imaginaire.lazy_config import LazyConfig, instantiate
from third_party.imaginaire.model import ImaginaireModel
from third_party.imaginaire.utils import callback, distributed, log, misc
from third_party.imaginaire.utils.checkpointer import Checkpointer
from method.runtime.optimizer_step import prepare_optimizer_step


@dataclass(frozen=True)
class TrainingClosure:
    """One accumulated forward/backward closure."""

    name: str
    closure: Callable[[], tuple[dict[str, torch.Tensor], torch.Tensor]]
    sync_backward: bool


@dataclass(frozen=True)
class OptimizerClosure:
    """One optimizer-owned forward/backward closure.

    ``accumulation_steps`` controls how many trainer microbatches contribute
    gradients before this closure's optimizer is stepped.
    """

    name: str
    closure: Callable[[], tuple[dict[str, torch.Tensor], torch.Tensor]]
    optimizer_key: str
    accumulation_steps: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.optimizer_key, str) or not self.optimizer_key:
            raise ValueError("optimizer closures require a non-empty optimizer key")
        value = self.accumulation_steps
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("OptimizerClosure accumulation_steps must be a positive integer")


class _ScalarMetrics:
    """Accumulate detached diagnostics without one add/div kernel per metric."""

    def __init__(self):
        self.totals = {}
        self.counts = {}

    def add(self, values):
        groups = {}
        for key, value in values.items():
            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                continue
            value = value.detach().float()
            if key not in self.totals:
                # Own the buffer: later in-place adds must not mutate a model's
                # output or a tensor already handed to a callback.
                self.totals[key] = value.clone()
                self.counts[key] = 1
            else:
                total = self.totals[key]
                if total.shape != value.shape or total.device != value.device:
                    self.totals[key] = total + value
                else:
                    groups.setdefault(value.device, []).append((total, value))
                self.counts[key] += 1
        for pairs in groups.values():
            totals, incoming = zip(*pairs)
            torch._foreach_add_(totals, incoming)

    def mean(self):
        groups = {}
        for key, total in self.totals.items():
            groups.setdefault(total.device, []).append(key)
        result = {}
        for keys in groups.values():
            means = torch._foreach_div(
                [self.totals[key] for key in keys],
                [self.counts[key] for key in keys],
            )
            result.update(zip(keys, means))
        return result


class VideoTrainer:
    """Run model-owned training closures using the shared video lifecycle.

    Executes gradient accumulation, mixed precision, distributed synchronization,
    optimizer updates and callbacks. Methods retain their objectives and update
    schedules; checkpoint loading restores the selected training components.

    Attributes:
        checkpointer (Checkpointer): checkpointer object to save/load model weights and optimizer states.
    """

    def __init__(self, config):
        """Constructor of the trainer.

        Args:
            config (Config): The config object for the Imaginaire codebase.
        """
        super().__init__()
        self.config = config
        self._validated_optimizer_model = None
        # Keep BF16 GEMMs on Tensor Core-friendly kernels. This is a global
        # performance hint only; it does not change model dtype or loss
        # semantics and is safe for the existing FSDP/CP topology.
        torch.set_float32_matmul_precision("high")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        # Set up the distributed computing environment.
        with misc.timer("init_distributed"):
            distributed.init()
            # Set up parallel states.
            if USE_MEGATRON:
                parallel_state.initialize_model_parallel(
                    pipeline_model_parallel_size=config.model_parallel.pipeline_model_parallel_size,
                    tensor_model_parallel_size=config.model_parallel.tensor_model_parallel_size,
                    context_parallel_size=config.model_parallel.context_parallel_size,
                )
                # `config.model_parallel.sequence_parallel` is a bool that indicates whether to use sequence parallelism.
                # It is not part of the original `parallel_state` API, so we need to set it manually.
                parallel_state.sequence_parallel = config.model_parallel.sequence_parallel
                if parallel_state.sequence_parallel:
                    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

        # Create the local job directory, save the config file, and pipe to a local log.
        if distributed.is_rank0():
            os.makedirs(config.job.path_local, exist_ok=True)
            # Save the config as .pkl for reproducibility.
            LazyConfig.save_pkl(config, f"{config.job.path_local}/config.pkl")
            # Save the config as .yaml for reading or parsing experiment hyperparameters.
            LazyConfig.save_yaml(config, f"{config.job.path_local}/config.yaml")
        dist.barrier()
        log.init_loguru_file(f"{config.job.path_local}/stdout.log")
        misc.print_environ_variables(["TORCH_HOME", "IMAGINAIRE_OUTPUT_ROOT"])
        # Set the random seed. If multi-GPU, different ranks are set with different seeds.
        misc.set_random_seed(seed=config.trainer.seed, by_rank=True)
        # Initialize cuDNN.
        torch.backends.cudnn.deterministic = config.trainer.cudnn.deterministic
        torch.backends.cudnn.benchmark = config.trainer.cudnn.benchmark
        # Floating-point precision settings.
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
        # Initialize the callback functions.
        self.callbacks = callback.CallBackGroup(config=config, trainer=self)
        # Initialize the model checkpointer.
        if config.checkpoint.type is None:
            self.checkpointer = Checkpointer(config.checkpoint, config.job, callbacks=self.callbacks)
        else:
            self.checkpointer: Checkpointer = instantiate(config.checkpoint.type, config.checkpoint, config.job, callbacks=self.callbacks)
        # Send a TimeoutError if a training step takes over timeout_period seconds.
        signal.signal(signal.SIGALRM, functools.partial(misc.timeout_handler, config.trainer.timeout_period))  # type: ignore

    def train(
        self,
        model: ImaginaireModel,
        dataloader_train: torch.utils.data.DataLoader,
        dataloader_val: torch.utils.data.DataLoader,
    ) -> None:
        """The training function.

        Args:
            model (ImaginaireModel): The PyTorch model.
            dataloader_train (torch.utils.data.DataLoader): The training data loader.
            dataloader_val (torch.utils.data.DataLoader): The validation data loader.
        """
        # Leaving this for backward compability for now, but we can think about moving this to model.on_train_start for all models.
        # Install stage-local decoder ownership before generic model lifecycle
        # traversal and optimizer/checkpoint setup.
        model.on_train_start(self.config.trainer.memory_format)
        model = model.to("cuda", memory_format=self.config.trainer.memory_format)  # type: ignore

        # Initialize the optimizer, scheduler, and grad_scaler.
        self.callbacks.on_optimizer_init_start()
        model.init_optimizer_scheduler(self.config.optimizer, self.config.scheduler)
        self._validated_optimizer_model = None
        grad_scaler = torch.amp.GradScaler("cuda", **self.config.trainer.grad_scaler_args)
        self.callbacks.on_optimizer_init_end()
        # Load the model checkpoint and get the starting iteration number.
        iteration = self.checkpointer.load(model, model.optimizer_dict, model.scheduler_dict, grad_scaler)
        starting_iteration = iteration
        grad_accum_iter = 0
        log.critical(f"Distributed parallelism mode: {self.config.trainer.distributed_parallelism}")
        if self.config.trainer.distributed_parallelism == "ddp":
            # Create a DDP model wrapper.
            model_ddp = distributed.parallel_model_wrapper(self.config.trainer.ddp, model)
        elif self.config.trainer.distributed_parallelism == "fsdp":
            model_ddp = model
        else:
            raise ValueError(f"Unknown distributed parallelism mode: {self.config.trainer.distributed_parallelism}")
        log.info("Starting training...")
        set_accumulation_steps = getattr(model, "set_gradient_accumulation_steps", None)
        if callable(set_accumulation_steps):
            set_accumulation_steps(self.config.trainer.grad_accum_iter)
        cycle_length = getattr(model, "training_iteration_microbatches", None)
        if callable(cycle_length):
            log.info(
                f"Phased training: {cycle_length()} microbatch calls per iteration, "
                f"{self.config.trainer.grad_accum_iter} microbatches per optimizer update"
            )
        self.callbacks.on_train_start(model, iteration=iteration)
        # Initial validation.
        if self.config.trainer.run_validation and iteration == 0:
            self.validate(model, dataloader_val, iteration=iteration)
        # Check the restored total before constructing a prefetcher: it eagerly
        # reads data, even when the checkpoint already completed the budget.
        while iteration < self.config.trainer.max_iter:
            dataloader_train_iter = misc.CUDAPrefetcher(
                dataloader_train, device="cuda"
            )
            while iteration < self.config.trainer.max_iter:
                self.callbacks.on_before_dataloading(iteration)
                try:
                    replay_batch = getattr(model, "replay_training_batch", None)
                    data_batch = replay_batch(grad_accum_iter) if callable(replay_batch) else None
                    if data_batch is None:
                        data_batch = next(dataloader_train_iter)
                except StopIteration:
                    break
                finally:
                    self.callbacks.on_after_dataloading(iteration)
                # CUDAPrefetcher has already moved this batch to CUDA.
                # The actual training step.
                self.callbacks.on_training_step_start(model, data_batch, iteration=iteration)
                self.callbacks.on_training_step_batch_start(model, data_batch, iteration=iteration)
                if not model.training:
                    model_ddp.train()
                output_batch, loss, grad_accum_iter = self.training_step(
                    model_ddp,
                    grad_scaler,
                    data_batch,
                    iteration=iteration,
                    grad_accum_iter=grad_accum_iter,
                )
                self.callbacks.on_training_step_batch_end(model, data_batch, output_batch, loss, iteration=iteration)
                # If the gradients are still being accumulated, continue to load the next training batch.
                if grad_accum_iter != 0:
                    del data_batch, output_batch, loss
                    continue
                # Do the following when an actual optimizer (update) step has been made.
                iteration += 1
                # Save checkpoint.
                if iteration % self.config.checkpoint.save_iter == 0:
                    self.checkpointer.save(model, model.optimizer_dict, model.scheduler_dict, grad_scaler, iteration=iteration)
                self.callbacks.on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)
                # Validation.
                if self.config.trainer.run_validation and iteration % self.config.trainer.validation_iter == 0:
                    self.validate(model, dataloader_val, iteration=iteration)
                # This iteration is successful; reset the timeout signal.
                signal.alarm(self.config.trainer.timeout_period)
                del data_batch, output_batch, loss
        log.success("Done with training.")
        if iteration > starting_iteration and iteration % self.config.checkpoint.save_iter != 0:
            self.checkpointer.save(model, model.optimizer_dict, model.scheduler_dict, grad_scaler, iteration=iteration)
        self.callbacks.on_train_end(model, iteration=iteration)
        self.checkpointer.finalize()
        distributed.barrier()
        self.callbacks.on_app_end()

    def training_step(
        self,
        model_ddp: torch.nn.Module | distributed.DistributedDataParallel,
        grad_scaler: torch.amp.GradScaler,
        data_batch: dict[str, torch.Tensor],
        iteration: int = 0,
        grad_accum_iter: int = 0,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, int]:
        """The training step.

        Args:
            model_ddp (torch.nn.Module | distributed.DistributedDataParallel): The model with a DDP wrapper or, the bare
              module, depending on whether distributed training is enabled or not.
            grad_scaler (torch.amp.GradScaler): The gradient scaler (for mixed precision training).
            data_batch (dict[str, torch.Tensor]): Data batch (dictionary of tensors).
            iteration (int): Current iteration number.
            grad_accum_iter (int): Microbatch cursor within the logical iteration.
              Phased models may consume several optimizer accumulation windows.

        Returns:
            output (dict[str, torch.Tensor]): The model output from the training data batch (dictionary of tensors).
            loss (torch.Tensor): The total loss of the training data batch.
            grad_accum_iter (int): Next microbatch cursor; zero only after the
              complete logical iteration (all D phases and G for phased GANs).
        """
        distributed_parallelism = self.config.trainer.distributed_parallelism
        if distributed_parallelism == "ddp":
            model = model_ddp.module
        else:
            model = model_ddp
        set_accumulation_steps = getattr(
            model, "set_gradient_accumulation_steps", None
        )
        if set_accumulation_steps is not None:
            set_accumulation_steps(self.config.trainer.grad_accum_iter)
        iteration_microbatches = self.config.trainer.grad_accum_iter
        cycle_length = getattr(model, "training_iteration_microbatches", None)
        phased_iteration = callable(cycle_length)
        if phased_iteration:
            iteration_microbatches = cycle_length()
        closure_specs = tuple(
            model.training_step_closures(
                data_batch, iteration, grad_accum_iter=grad_accum_iter,
            )
        )
        if not closure_specs:
            raise ValueError("training_step_closures returned no closures")
        uses_optimizer_closures = isinstance(closure_specs[0], OptimizerClosure)
        if distributed_parallelism == "ddp" and uses_optimizer_closures:
            raise ValueError(
                "optimizer-specific closures require FSDP; DDP reducer lifecycle "
                "is not supported"
            )
        if uses_optimizer_closures and getattr(self, "_validated_optimizer_model", None) is not model:
            self._validate_optimizer_closure_optimizers(model, closure_specs)
            self._validated_optimizer_model = model

        output_batch = {}
        loss_terms = []
        if grad_accum_iter == 0 and phased_iteration:
            self._cycle_metrics = _ScalarMetrics()
            self._cycle_losses = _ScalarMetrics()
        optimizer_steps_remaining = 0
        if uses_optimizer_closures:
            for closure_spec in closure_specs:
                accumulation_steps = closure_spec.accumulation_steps
                if self.config.trainer.grad_accum_iter % accumulation_steps != 0:
                    raise ValueError(
                        f"grad_accum_iter={self.config.trainer.grad_accum_iter} "
                        f"must be divisible by closure accumulation_steps={accumulation_steps}"
                    )
                if (grad_accum_iter + 1) % accumulation_steps == 0:
                    optimizer_steps_remaining += 1
        earlier_step_overflow = False

        def step_optimizer(optimizer_key: str) -> None:
            nonlocal optimizer_steps_remaining, earlier_step_overflow
            was_skipped = self._step_optimizer_key(
                model,
                model_ddp,
                grad_scaler,
                optimizer_key,
                iteration=iteration,
                update_grad_scaler=False,
            )
            optimizer_steps_remaining -= 1
            if optimizer_steps_remaining:
                earlier_step_overflow |= was_skipped
                if grad_scaler.is_enabled():
                    # Multiple optimizer closures may share a loss scale.
                    # Reset GradScaler's per-optimizer state, keeping the scale and
                    # growth tracker fixed until every D/G backward in this
                    # accumulation window has used the same scale.
                    grad_scaler.update(new_scale=grad_scaler._get_scale_async())
                return

            if grad_scaler.is_enabled() and earlier_step_overflow:
                # Intermediate state resets intentionally retained the scale.
                # Fold any earlier overflow into the final public update so
                # backoff/growth happens exactly once for the whole window.
                optimizer = model.optimizer_dict[optimizer_key]
                found_infs = grad_scaler._found_inf_per_device(optimizer)
                if not found_infs:
                    raise RuntimeError(
                        "GradScaler recorded no inf check for the final optimizer step"
                    )
                next(iter(found_infs.values())).fill_(1.0)
            grad_scaler.update()

        for closure_spec in closure_specs:
            if uses_optimizer_closures:
                closure = closure_spec.closure
                optimizer_key = closure_spec.optimizer_key
                accumulation_steps = closure_spec.accumulation_steps
                sync_this_backward = (
                    (grad_accum_iter + 1) % accumulation_steps == 0
                )
                step_this_closure = sync_this_backward
                loss_divisor = accumulation_steps
            else:
                closure = closure_spec.closure
                is_last_accum = grad_accum_iter == self.config.trainer.grad_accum_iter - 1
                optimizer_key = None
                sync_this_backward = is_last_accum and closure_spec.sync_backward
                step_this_closure = False
                loss_divisor = self.config.trainer.grad_accum_iter

            with distributed.ddp_sync_grad(model_ddp, sync_this_backward):
                self.callbacks.on_before_forward(iteration=iteration)
                out_i, loss_i = self._run_training_closure(
                    model,
                    model_ddp,
                    closure,
                    distributed_parallelism=distributed_parallelism,
                )
                self.callbacks.on_after_forward(iteration=iteration)

                # IMPORTANT: don't return graph-tensors in out_i (detach them inside the model)
                output_batch.update(out_i)

                self.callbacks.on_before_backward(model_ddp, loss_i, iteration=iteration)
                # A leaf or view can share optimizer-owned storage. Keep its
                # reported value independent of the subsequent parameter step.
                loss_sum = (
                    loss_i
                    if loss_i.ndim == 0 and not loss_i.is_leaf and loss_i._base is None
                    else loss_i.sum()
                )
                scaled_loss = loss_sum / loss_divisor
                grad_scaler.scale(scaled_loss).backward()
                model.on_after_backward(
                    optimizer_key=optimizer_key,
                    sync_gradients=sync_this_backward,
                )
                self.callbacks.on_after_backward(model_ddp, iteration=iteration)

            if uses_optimizer_closures and step_this_closure:
                step_optimizer(optimizer_key)

            loss_terms.append(loss_sum.detach().float())
            if phased_iteration:
                # Preserve both D and G diagnostics for the end-of-cycle
                # callback, averaging each scalar over its own phase samples.
                self._cycle_metrics.add(out_i)
                self._cycle_losses.add({optimizer_key: loss_terms[-1]})

        loss = loss_terms[0] if len(loss_terms) == 1 else torch.stack(loss_terms).sum()
        if uses_optimizer_closures:
            grad_accum_iter += 1
            if grad_accum_iter == iteration_microbatches:
                grad_accum_iter = 0
                if phased_iteration:
                    output_batch.update(self._cycle_metrics.mean())
                    loss = torch.stack(list(self._cycle_losses.mean().values())).sum()
                    self._cycle_metrics = self._cycle_losses = None
        else:
            # Legacy TrainingClosure path counts the current microbatch before
            # deciding whether the shared optimizer is ready to step.
            grad_accum_iter += 1
            if grad_accum_iter == self.config.trainer.grad_accum_iter:
                self._step_optimizers(
                    model, model_ddp, grad_scaler, iteration=iteration
                )
                grad_accum_iter = 0
        return output_batch, loss, grad_accum_iter

    @staticmethod
    def _run_training_closure(
        model: ImaginaireModel,
        model_ddp: ImaginaireModel,
        closure: Callable[[], tuple[dict[str, torch.Tensor], torch.Tensor]],
        *,
        distributed_parallelism: str,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        if distributed_parallelism != "ddp":
            return closure()

        original_forward = model.forward
        model.forward = closure
        try:
            return model_ddp()
        finally:
            model.forward = original_forward

    def _validate_optimizer_closure_optimizers(
        self,
        model: ImaginaireModel,
        closure_specs: tuple[OptimizerClosure, ...],
    ) -> None:
        # Optimizer membership is fixed for a training run; validate all phases
        # once, before the first forward, rather than rescanning every microbatch.
        optimizer_keys = tuple(dict.fromkeys(
            (*getattr(model, "training_optimizer_keys", ()),
             *model.optimizer_dict,
             *(spec.optimizer_key for spec in closure_specs))
        ))
        for key in optimizer_keys:
            if key not in model.optimizer_dict:
                raise ValueError(f"unknown optimizer key {key!r}")
            if key not in model.scheduler_dict:
                raise ValueError(f"missing scheduler for optimizer key {key!r}")

        parameter_owners: dict[int, str] = {}
        for key in optimizer_keys:
            optimizer = model.optimizer_dict[key]
            owned_parameters: set[int] = set()
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    parameter_id = id(parameter)
                    if parameter_id in owned_parameters:
                        raise ValueError(
                            f"optimizer {key!r} contains a duplicate parameter"
                        )
                    owned_parameters.add(parameter_id)
                    previous_owner = parameter_owners.get(parameter_id)
                    if previous_owner is not None:
                        raise ValueError(
                            f"optimizers {previous_owner!r} and {key!r} share a parameter"
                        )
                    parameter_owners[parameter_id] = key

    def _step_optimizer_key(
        self,
        model: ImaginaireModel,
        model_ddp: ImaginaireModel,
        grad_scaler: torch.amp.GradScaler,
        optimizer_key: str,
        *,
        iteration: int,
        update_grad_scaler: bool = True,
    ) -> bool:
        wait_for_reductions = getattr(
            model, "wait_for_pending_tracker_reductions", None
        )
        if callable(wait_for_reductions):
            wait_for_reductions()
        optimizer = model.optimizer_dict[optimizer_key]
        scheduler = model.scheduler_dict[optimizer_key]
        was_skipped = self._apply_optimizer(
            model_ddp, optimizer, scheduler, grad_scaler, iteration=iteration,
        )
        if update_grad_scaler:
            grad_scaler.update()
        self._finish_optimizer(
            model, model_ddp, optimizer, scheduler,
            was_skipped=was_skipped, iteration=iteration,
        )
        return was_skipped

    def _apply_optimizer(
        self, model_ddp, optimizer, scheduler, grad_scaler, *, iteration: int,
    ) -> bool:
        """Unscale/clip/step without changing the scale shared by this window."""
        trainer_config = getattr(getattr(self, "config", None), "trainer", None)
        prepare_optimizer_step(trainer_config, optimizer, grad_scaler)
        self.callbacks.on_before_optimizer_step(
            model_ddp,
            optimizer,
            scheduler,
            grad_scaler,
            iteration=iteration,
        )
        grad_scaler.step(optimizer)
        return self._grad_scaler_skipped_optimizer(grad_scaler, optimizer)

    def _finish_optimizer(
        self, model, model_ddp, optimizer, scheduler, *, was_skipped: bool, iteration: int,
    ) -> None:
        """Advance schedules/EMA only for successful steps, then release grads."""
        if not was_skipped:
            scheduler.step()
            model.on_before_zero_grad(
                optimizer, scheduler, iteration=iteration
            )
            self.callbacks.on_before_zero_grad(
                model_ddp,
                optimizer,
                scheduler,
                iteration=iteration,
            )
        optimizer.zero_grad(set_to_none=True)


    def _step_optimizers(
        self,
        model: ImaginaireModel,
        model_ddp: ImaginaireModel,
        grad_scaler: torch.amp.GradScaler,
        *,
        iteration: int,
    ) -> None:
        wait_for_reductions = getattr(
            model, "wait_for_pending_tracker_reductions", None
        )
        if callable(wait_for_reductions):
            wait_for_reductions()
        optimizer_scheduler_pairs = list(
            zip(
                model.get_optimizers(iteration),
                model.get_lr_schedulers(iteration),
                strict=True,
            )
        )
        optimizer_was_skipped: list[bool] = []
        for optimizer, scheduler in optimizer_scheduler_pairs:
            optimizer_was_skipped.append(
                self._apply_optimizer(
                    model_ddp, optimizer, scheduler, grad_scaler, iteration=iteration,
                )
            )

        # All gradients were produced with the same scale. Update it only after
        # every optimizer has consumed those gradients.
        grad_scaler.update()

        for (optimizer, scheduler), was_skipped in zip(
            optimizer_scheduler_pairs, optimizer_was_skipped, strict=True
        ):
            self._finish_optimizer(
                model, model_ddp, optimizer, scheduler,
                was_skipped=was_skipped, iteration=iteration,
            )

    @staticmethod
    def _grad_scaler_skipped_optimizer(
        grad_scaler: torch.amp.GradScaler,
        optimizer: torch.optim.Optimizer,
    ) -> bool:
        if not grad_scaler.is_enabled():
            return False
        found_inf_per_device = grad_scaler._found_inf_per_device(optimizer)
        return any(found_inf.item() != 0 for found_inf in found_inf_per_device.values())

    @torch.no_grad()
    def validate(self, model: ImaginaireModel, dataloader_val: torch.utils.data.DataLoader, iteration: int = 0) -> None:
        """Validate on the full validation dataset.

        Args:
            model (ImaginaireModel): The PyTorch model.
            dataloader_val (torch.utils.data.DataLoader): The validation data loader.
            iteration (int): Current iteration number.
        """
        self.callbacks.on_validation_start(model, dataloader_val, iteration=iteration)
        model.eval()
        # Evaluate on the full validation set.
        validation_scope = (
            model.ema_scope("validation")
            if hasattr(model, "ema_scope")
            else nullcontext()
        )
        with validation_scope:
            for val_iter, data_batch in enumerate(dataloader_val):
                if self.config.trainer.max_val_iter is not None and val_iter >= self.config.trainer.max_val_iter:
                    break
                data_batch = misc.to(data_batch, device="cuda")
                self.callbacks.on_validation_step_start(model, data_batch, iteration=iteration)
                output_batch, loss = model.validation_step(data_batch, iteration)
                self.callbacks.on_validation_step_end(model, data_batch, output_batch, loss, iteration=iteration)
        self.callbacks.on_validation_end(model, iteration=iteration)
