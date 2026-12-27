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

from typing import Any, List

import attrs

from third_party.imaginaire import config
from third_party.imaginaire.utils.config_helper import import_all_modules_from_package
from method.configs.experiments.rcm.defaults.trainer import register_trainer
from method.configs.experiments.rcm.defaults.checkpoint import register_checkpoint
from method.configs.experiments.rcm.defaults.ema import register_ema
from method.configs.defaults.optimizer import register_optimizer, register_optimizer_fake_score
from method.configs.defaults.scheduler import register_scheduler
from method.configs.defaults.conditioner import register_conditioner
from method.configs.experiments.rcm.defaults.callbacks import register_callbacks
from method.configs.experiments.rcm.defaults.ckpt_type import register_ckpt_type
from method.configs.experiments.rcm.defaults.dataloader import register_dataloader
from method.configs.experiments.rcm.defaults.tokenizer import register_tokenizer
from method.configs.experiments.rcm.defaults.model import register_model
from method.configs.experiments.rcm.defaults.net import (
    register_net,
    register_net_bidirectional_teacher,
    register_net_causal_teacher,
    register_net_fake_score,
    register_net_teacher,
)


@attrs.define(slots=False)
class Config(config.Config):
    # default config groups that will be used unless overwritten
    # see config groups registered below and in method/configs/defaults/
    defaults: List[Any] = attrs.field(
        factory=lambda: [
            "_self_",
            {"trainer": "standard"},
            {"data_train": "dummy"},
            {"data_val": "dummy"},
            {"optimizer": "fusedadamw"},
            {"scheduler": "lambdalinear"},
            {"callbacks": "basic"},
            {"checkpoint": "local"},
            {"ckpt_type": "dcp"},
            {"model": "fsdp_t2v_distill_rcm"},
            {"net": None},
            {"net_teacher": None},
            {"net_causal_teacher": None},
            {"net_bidirectional_teacher": None},
            {"net_fake_score": None},
            {"optimizer_fake_score": "fusedadamw"},
            {"conditioner": "text_nodrop"},
            {"ema": "power"},
            {"tokenizer": "wan2pt1_tokenizer"},
            # the list is with order, we need global experiment to be the last one
            {"experiment": None},
        ]
    )


def make_config() -> Config:
    c = Config(
        model=None,
        optimizer=None,
        scheduler=None,
        dataloader_train=None,
        dataloader_val=None,
    )

    # Specifying values through instances of attrs
    c.job.project = "rCM"  # this decides the wandb project name
    c.job.group = "debug"
    c.job.name = "delete_${now:%Y-%m-%d}_${now:%H-%M-%S}"

    c.trainer.max_iter = 400_000
    c.trainer.logging_iter = 100
    c.trainer.validation_iter = 100
    c.trainer.run_validation = False
    c.trainer.callbacks = None

    # Call this function to register config groups for advanced overriding. the order follows the default config groups
    register_trainer()
    register_dataloader()
    register_optimizer()
    register_optimizer_fake_score()
    register_scheduler()
    register_callbacks()
    register_checkpoint()
    register_ckpt_type()
    register_model()
    register_net()
    register_net_teacher()
    register_net_causal_teacher()
    register_net_bidirectional_teacher()
    register_net_fake_score()
    register_conditioner()
    register_ema()
    register_tokenizer()

    # experiment config are defined in the experiments folder
    import_all_modules_from_package("method.configs.experiments.rcm.recipes.bidirectional", reload=True)
    import_all_modules_from_package("method.configs.experiments.rcm.recipes.causal", reload=True)
    return c
