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

from dataclasses import dataclass
from typing import List

import torch
import wandb

from third_party.imaginaire.model import ImaginaireModel
from third_party.imaginaire.utils import distributed
from third_party.imaginaire.utils.callback import Callback
from method.runtime.grad_norm import clip_grad_norm_


@torch.jit.script
def _fused_nan_to_num(params: List[torch.Tensor]):
    for param in params:
        torch.nan_to_num(param, nan=0.0, posinf=0.0, neginf=0.0, out=param)


@dataclass
class _MagnitudeRecord:
    state: float | torch.Tensor = 0.0
    iter_count: int = 0

    def reset(self) -> None:
        self.state = 0.0
        self.iter_count = 0

    def update(self, cur_state: torch.Tensor) -> None:
        self.state += cur_state
        self.iter_count += 1

    def get_stat(self) -> float:
        if self.iter_count > 0:
            avg_state = self.state / self.iter_count
            avg_state = avg_state.item()
        else:
            avg_state = 0
        self.reset()
        return avg_state


def _optimizer_name(model: object, optimizer: torch.optim.Optimizer) -> str:
    optimizer_dict = getattr(model, "optimizer_dict", None)
    if isinstance(optimizer_dict, dict):
        for name, candidate in optimizer_dict.items():
            if candidate is optimizer:
                return str(name)
    return "optimizer"


class GradClip(Callback):
    """Log gradient norms computed by the trainer's mandatory clipping step."""

    def __init__(self, clip_norm=1.0, force_finite: bool = True):
        self.clip_norm = clip_norm
        self.force_finite = force_finite

        self.img_mag_log: dict[str, _MagnitudeRecord] = {}
        self.video_mag_log: dict[str, _MagnitudeRecord] = {}
        self._cur_logs = self.video_mag_log

    def on_training_step_start(self, model, data_batch: dict[str, torch.Tensor], iteration: int = 0) -> None:
        del iteration
        is_image_batch = getattr(model, "is_image_batch", None)
        if callable(is_image_batch) and is_image_batch(data_batch):
            self._cur_logs = self.img_mag_log
        else:
            self._cur_logs = self.video_mag_log

    def on_before_optimizer_step(
        self,
        model_ddp: distributed.DistributedDataParallel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        del scheduler, iteration
        if isinstance(model_ddp, distributed.DistributedDataParallel):
            model = model_ddp.module
        else:
            model = model_ddp

        total_norm = getattr(optimizer, "_last_grad_norm", None)
        if total_norm is None:
            # Compatibility for third-party trainers that have not adopted
            # prepare_optimizer_step yet. The in-tree trainers always set the
            # norm before invoking callbacks, so normal training never relies
            # on this fallback for clipping correctness.
            parameters_by_id = {
                id(parameter): parameter
                for group in optimizer.param_groups
                for parameter in group["params"]
                if parameter.grad is not None
            }
            parameters = tuple(parameters_by_id.values())
            if not parameters:
                return
            if self.force_finite:
                _fused_nan_to_num([parameter.grad for parameter in parameters])
            grad_scaler.unscale_(optimizer)
            clip_norm = (
                self.clip_norm
                if getattr(getattr(model, "config", None), "grad_clip", True)
                else 1e12
            )
            total_norm = clip_grad_norm_(parameters, max_norm=clip_norm)
        name = _optimizer_name(model, optimizer)
        self._cur_logs.setdefault(name, _MagnitudeRecord()).update(total_norm)

    def on_training_step_end(
        self,
        model: ImaginaireModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        del model, data_batch, output_batch, loss
        if iteration % self.config.trainer.logging_iter != 0:
            return
        payload = self._consume_logs()
        payload["iteration"] = iteration
        if wandb.run:
            wandb.log(payload, step=iteration)

    def _consume_logs(self) -> dict[str, float]:
        payload: dict[str, float] = {}
        for media, records in (
            ("image", self.img_mag_log),
            ("video", self.video_mag_log),
        ):
            names = [name for name, record in records.items() if record.iter_count > 0]
            stats = {name: records[name].get_stat() for name in names}
            for name, value in stats.items():
                payload[f"clip_grad_norm/{media}/{name}"] = value
            if len(stats) == 1:
                payload[f"clip_grad_norm/{media}"] = next(iter(stats.values()))
        return payload
