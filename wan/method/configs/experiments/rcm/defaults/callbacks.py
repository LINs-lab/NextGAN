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

from hydra.core.config_store import ConfigStore
from third_party.imaginaire.callbacks.low_precision import LowPrecisionCallback
from third_party.imaginaire.callbacks.manual_gc import ManualGarbageCollection
from third_party.imaginaire.lazy_config import LazyCall as L
from method.sampling.rcm_callbacks import EveryNDrawSample_Distill
from method.training.callbacks.grad_clip import GradClip
from method.training.callbacks.iter_speed import IterSpeed
from method.training.callbacks.wandb_log import WandbCallback

BASIC_CALLBACKS = dict(
    grad_clip=L(GradClip)(),
    low_prec=L(LowPrecisionCallback)(update_iter=1),
    iter_speed=L(IterSpeed)(
        every_n="${trainer.logging_iter}",
        save_s3_every_log_n=10,
    ),
    manual_gc=L(ManualGarbageCollection)(every_n=5),
)

WANDB_CALLBACK = dict(
    wandb=L(WandbCallback)(
        logging_iter_multipler=1,
        save_logging_iter_multipler=10,
    ),
)

VIZ_ONLINE_SAMPLING_DISTILL_CALLBACKS = dict(
    every_n_sample_reg=L(EveryNDrawSample_Distill)(
        every_n=5000,
    ),
    every_n_sample_ema=L(EveryNDrawSample_Distill)(
        every_n=5000,
        is_ema=True,
    ),
)


def register_callbacks():
    cs = ConfigStore.instance()
    cs.store(group="callbacks", package="trainer.callbacks", name="basic", node=BASIC_CALLBACKS)
    cs.store(group="callbacks", package="trainer.callbacks", name="wandb", node=WANDB_CALLBACK)
    cs.store(group="callbacks", package="trainer.callbacks", name="viz_online_sampling_distill", node=VIZ_ONLINE_SAMPLING_DISTILL_CALLBACKS)
