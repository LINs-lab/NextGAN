"""PyTorch pipeline runtime integration for stateful decoder stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe

ScheduleName = Literal["gpipe", "1f1b"]


class _IndependentPipelineModule(nn.Module):
    """Adapt one complete temporal stream to a tensor-only pipeline stage."""

    def __init__(self, stage: nn.Module) -> None:
        super().__init__()
        if not hasattr(stage, "initial_state") or not hasattr(stage, "forward_step"):
            raise TypeError("stage must implement initial_state() and forward_step()")
        self.stage = stage

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim < 1 or value.shape[0] != 1:
            raise ValueError(
                "pipeline microbatch batch size must be 1; "
                f"got activation shape {tuple(value.shape)}"
            )
        output, _ = self.stage.forward_step(value, self.stage.initial_state())
        return output


@dataclass(frozen=True)
class TorchPipelineConfig:
    num_stages: int
    num_microbatches: int
    schedule: ScheduleName = "gpipe"

    def __post_init__(self) -> None:
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (self.num_stages, self.num_microbatches)
        ):
            raise ValueError("num_stages and num_microbatches must be integers")
        if self.num_stages < 1 or self.num_microbatches < 1:
            raise ValueError("num_stages and num_microbatches must be positive")
        if self.schedule not in {"gpipe", "1f1b"}:
            raise ValueError(f"unsupported pipeline schedule {self.schedule!r}")


class TorchDecoderPipeline:
    """Construct the native PyTorch stage and schedule for one PP rank.

    Every pipeline microbatch is one complete, independent temporal stream.
    Stage-local causal cache exists only inside the stage forward and is never
    transmitted. Splitting one video's temporal chunks across microbatches is
    intentionally unsupported because native GPipe/1F1B schedules do not model
    cross-microbatch autograd dependencies.
    """

    def __init__(
        self,
        module: _IndependentPipelineModule,
        *,
        stage_index: int,
        config: TorchPipelineConfig,
        device: torch.device,
        group: dist.ProcessGroup,
        input_args: tuple[torch.Tensor],
        output_args: tuple[torch.Tensor],
    ) -> None:
        if isinstance(stage_index, bool) or not isinstance(stage_index, int):
            raise ValueError("stage_index must be an integer")
        if dist.get_world_size(group) != config.num_stages:
            raise ValueError(
                f"pipeline group size {dist.get_world_size(group)} does not match "
                f"num_stages={config.num_stages}"
            )
        group_rank = dist.get_rank(group)
        if not 0 <= stage_index < config.num_stages:
            raise ValueError(
                f"stage_index {stage_index} is outside [0, {config.num_stages})"
            )
        if stage_index != group_rank:
            raise ValueError(
                f"stage_index {stage_index} must match pipeline group rank {group_rank}"
            )
        for name, args in (("input", input_args), ("output", output_args)):
            if len(args) != 1:
                raise ValueError(f"pipeline {name}_args must contain one activation")
            activation = args[0]
            if activation.ndim < 1 or activation.shape[0] != 1:
                raise ValueError(
                    f"pipeline {name} activation metadata requires microbatch batch size 1, "
                    f"got {tuple(activation.shape)}"
                )
        self.config = config
        self.module = module
        self.num_stages = config.num_stages
        self.stage_index = stage_index
        self.group = group
        self.device = device
        self.input_shape = tuple(input_args[0].shape)
        self.output_shape = tuple(output_args[0].shape)
        self.input_dtype = input_args[0].dtype
        self.output_dtype = output_args[0].dtype
        self.input_device = input_args[0].device
        self.output_device = output_args[0].device
        self._input_args = tuple(value.detach() for value in input_args)
        self._output_args = tuple(value.detach() for value in output_args)
        self.stage = PipelineStage(
            module,
            stage_index=stage_index,
            num_stages=config.num_stages,
            device=device,
            input_args=input_args,
            output_args=output_args,
            group=group,
        )

    def schedule(self, *, loss_fn=None, forward_only: bool = False):
        # Schedule1F1B in PyTorch 2.6 enters its backward state machine even
        # without a loss function. A pure forward must use GPipe.
        if (
            not forward_only
            and self.config.schedule == "1f1b"
            and self.config.num_stages > 1
            and dist.get_backend(self.group) == "gloo"
        ):
            # PyTorch's multi-stage 1F1B P2P schedule can deadlock with the
            # Gloo process group (the production path uses NCCL). Fail before
            # posting any P2P requests instead of leaving a CPU test or a
            # misconfigured job hanging indefinitely.
            raise RuntimeError(
                "multi-stage 1f1b pipeline schedule is unsupported with the "
                "Gloo backend; use schedule='gpipe' or NCCL"
            )
        schedule_type = (
            ScheduleGPipe
            if forward_only or self.config.schedule == "gpipe"
            else Schedule1F1B
        )
        return schedule_type(
            self.stage,
            n_microbatches=self.config.num_microbatches,
            loss_fn=loss_fn,
        )

    def _runtime_input_error(self, args, kwargs) -> str | None:
        if self.stage_index == 0:
            if len(args) != 1 or not isinstance(args[0], torch.Tensor):
                return "pipeline stage 0 requires one input activation tensor"
            value = args[0]
            expected = (self.config.num_microbatches, *self.input_shape[1:])
            if tuple(value.shape) != expected:
                return f"pipeline input has shape {tuple(value.shape)}, expected {expected}"
            if value.dtype != self.input_dtype or value.device != self.input_device:
                return (
                    f"pipeline input dtype/device is {value.dtype}/{value.device}, "
                    f"expected {self.input_dtype}/{self.input_device}"
                )
        target = kwargs.get("target")
        if target is not None and self.stage_index == self.config.num_stages - 1:
            if not isinstance(target, torch.Tensor):
                return "pipeline target must be a tensor"
            expected = (self.config.num_microbatches, *self.output_shape[1:])
            if tuple(target.shape) != expected:
                return f"pipeline target has shape {tuple(target.shape)}, expected {expected}"
            if target.dtype != self.output_dtype or target.device != self.output_device:
                return (
                    f"pipeline target dtype/device is {target.dtype}/{target.device}, "
                    f"expected {self.output_dtype}/{self.output_device}"
                )
        return None

    def _collective_preflight(self, local_error: str | None) -> None:
        flag = torch.tensor(
            int(local_error is not None), dtype=torch.int32, device=self.device
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.group)
        if flag.item():
            errors: list[str | None] = [None] * self.config.num_stages
            dist.all_gather_object(errors, local_error, group=self.group)
            failures = [error for error in errors if error is not None]
            raise ValueError(
                "pipeline runtime preflight failed: " + "; ".join(failures)
            )

    def run(self, schedule, *args, preflight_error: str | None = None, **kwargs):
        """Run independent full-stream microbatches after collective preflight."""
        local_error = preflight_error or self._runtime_input_error(args, kwargs)
        self._collective_preflight(local_error)
        return schedule.step(*args, **kwargs)

    def rebuild(self, *, schedule: ScheduleName | None = None) -> "TorchDecoderPipeline":
        """Create fresh PipelineStage communication/runtime state for recomputation."""

        config = self.config
        if schedule is not None and schedule != config.schedule:
            config = TorchPipelineConfig(
                num_stages=config.num_stages,
                num_microbatches=config.num_microbatches,
                schedule=schedule,
            )
        return TorchDecoderPipeline(
            self.module,
            stage_index=self.stage_index,
            config=config,
            device=self.device,
            group=self.group,
            input_args=self._input_args,
            output_args=self._output_args,
        )

    @classmethod
    def from_stage(
        cls,
        stage: nn.Module,
        *,
        stage_index: int,
        config: TorchPipelineConfig,
        device: torch.device,
        group: dist.ProcessGroup,
        input_args: tuple[torch.Tensor],
        output_args: tuple[torch.Tensor],
    ) -> "TorchDecoderPipeline":
        module = _IndependentPipelineModule(stage).to(device)
        return cls(
            module,
            stage_index=stage_index,
            config=config,
            device=device,
            group=group,
            input_args=input_args,
            output_args=output_args,
        )
