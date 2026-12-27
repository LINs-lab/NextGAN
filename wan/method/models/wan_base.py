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

"""Method-neutral Wan precision, network construction and CP synchronization.

Network roles, objectives, representation trackers and optimizer schedules belong
in the method layers. This base registers no model containers or extra state.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable, ContextManager

import torch
from torch import nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard

from third_party.imaginaire.lazy_config import LazyDict, instantiate as lazy_instantiate
from third_party.imaginaire.model import ImaginaireModel
from method.runtime.context_parallel import broadcast
from method.runtime.dtensor_helper import broadcast_dtensor_model_states

try:
    from megatron.core import parallel_state
except ImportError:
    parallel_state = None


class WanBase(ImaginaireModel):
    """Own Wan infrastructure shared by representation and rCM methods."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.precision = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[config.precision]
        self.tensor_kwargs = {"device": "cuda", "dtype": self.precision}

    def build_wan_network(
        self,
        net_config: LazyDict,
        *,
        before_shard: Callable[[nn.Module], None] | None = None,
        after_init: Callable[[nn.Module], None] | None = None,
        materialization_context: Callable[[], ContextManager] | None = None,
    ) -> nn.Module:
        """Materialize one Wan network without assigning its method-specific role.

        The caller retains setup order and the returned network's attribute name.
        Optional transforms run on meta weights before sharding and on materialized
        initialized weights before their initial distributed broadcast.
        """
        with torch.device("meta"):
            net = lazy_instantiate(net_config)
            if before_shard is not None:
                before_shard(net)
        if self.fsdp_device_mesh is not None:
            policy = MixedPrecisionPolicy(reduce_dtype=torch.float32)
            net.fully_shard(mesh=self.fsdp_device_mesh, mp_policy=policy)
            net = fully_shard(
                net,
                mesh=self.fsdp_device_mesh,
                mp_policy=policy,
                reshard_after_forward=True,
            )
        context = (
            materialization_context()
            if materialization_context is not None
            else nullcontext()
        )
        with context:
            net.to_empty(device="cuda")
            net.init_weights()
            if after_init is not None:
                after_init(net)
        if self.fsdp_device_mesh is not None:
            broadcast_dtensor_model_states(net, self.fsdp_device_mesh)
        return net

    @staticmethod
    def get_context_parallel_group():
        if parallel_state is not None and parallel_state.is_initialized():
            return parallel_state.get_context_parallel_group()
        return None

    def sync(self, *args, tensor_contract: str | None = None):
        """Synchronize CP tensors or condition objects without sampling randomness."""
        cp_group = self.get_context_parallel_group()
        cp_size = 1 if cp_group is None else cp_group.size()
        if cp_size > 1:
            out = tuple(
                broadcast(
                    arg, cp_group,
                    assume_same_tensor_metadata=tensor_contract is not None,
                    tensor_contract=(
                        f"{tensor_contract}.{index}" if tensor_contract is not None else None
                    ),
                )
                if isinstance(arg, torch.Tensor)
                else arg.broadcast(cp_group)
                for index, arg in enumerate(args)
            )
        else:
            out = args
        return out[0] if len(out) == 1 else out
