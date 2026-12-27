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

"""
Distributed checkpoint (DCP) directory structure and storage backends.

The checkpointer saves model state in a sharded format across multiple processes:

self.save_dirname/
├── iter_000000005/                    # Checkpoint at iteration 5
│   ├── model/                         # Model state shards
│   │   ├── __0_0.distcp              # Shard 0 from rank 0
│   │   └── __1_0.distcp              # Shard 1 from rank 1
│   ├── optim/                        # Optimizer state shards
│   │   ├── __0_0.distcp              # Shard 0 from rank 0
│   │   └── __1_0.distcp              # Shard 1 from rank 1
│   ├── scheduler/                    # Learning rate scheduler state
│   │   ├── __0_0.distcp              # Shard 0 from rank 0
│   │   └── __1_0.distcp              # Shard 1 from rank 1
│   └── trainer/                      # Additional training state
│       ├── __0_0.distcp              # Shard 0 from rank 0
│       └── __1_0.distcp              # Shard 1 from rank 1
└── latest_checkpoint.txt             # Points to most recent checkpoint folder, e.g. iter_000000005

The sharded format enables efficient distributed saving/loading by:
1. Parallelizing I/O across processes
2. Reducing memory usage per process
3. Supporting strict and partial distributed restores
"""


import functools
import os
import time
import types
import warnings
from collections import namedtuple
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
from omegaconf import DictConfig, ListConfig
from torch import nn
import torch.distributed
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful

from third_party.imaginaire.config import CheckpointConfig, JobConfig
from third_party.imaginaire.model import ImaginaireModel
from third_party.imaginaire.utils import callback, log, misc
from third_party.imaginaire.utils.easy_io import easy_io

try:
    from torch.distributed.checkpoint.default_planner import (
        DefaultLoadPlanner as _DefaultLoadPlanner,
    )
    from torch.distributed.checkpoint.default_planner import (
        DTensor,
        LoadPlan,
        _create_read_items,
        _version,
        flatten_state_dict,
    )
    from torch.distributed.checkpoint.metadata import Metadata, TensorStorageMetadata

    def create_default_local_load_plan(
        state_dict: dict[str, Any],
        metadata: Metadata,
        strict: bool = True,
        dcp_allow_mismatched_size: bool = False,
    ) -> LoadPlan:
        requests = []
        """
        Create the ``LoadPlan`` used by DefaultLoadPlanner.

        It produces one read item per value in ``state_dict`` using the metadata in ``metadata``.

        The default behavior is to match key exactly between state_dict and metadata.
        It handles resharding by issuing multiple read requests against storage in order to match
        load requirements.
        """

        for fqn, obj in state_dict.items():
            if fqn.endswith("._extra_state"):  # dirty TE attention package!
                continue
            # ignore state_dict keys which do not exist in `state_dict` if strict=False
            if fqn not in metadata.state_dict_metadata:
                if strict:
                    raise RuntimeError(f"Missing key in checkpoint state_dict: {fqn}.")
                else:
                    continue

            md = metadata.state_dict_metadata[fqn]

            if not dcp_allow_mismatched_size:
                if isinstance(md, TensorStorageMetadata) and getattr(obj, "size", None) is not None and md.size != obj.size():
                    if not strict:
                        log.critical(f"Size mismatch between saved {md.size} and current: {obj.size()} for {fqn}")
                        continue
                    else:
                        raise ValueError(
                            f"Size mismatch between saved {md.size} and current: {obj.size()} for {fqn}",
                        )
            # Since DTensor supports submesh, adding extra check to ensure _create_read_items()
            # gets called only when the current rank is part of the mesh for the corresponding DTensor.
            if isinstance(obj, DTensor):
                if obj.device_mesh.get_coordinate() is not None:
                    requests += _create_read_items(fqn, md, obj)
            else:
                requests += _create_read_items(fqn, md, obj)

        return LoadPlan(requests)

    class DefaultLoadPlanner(_DefaultLoadPlanner):
        def set_partial_channel_weight(self, dcp_allow_mismatched_size: bool):
            self.dcp_allow_mismatched_size = dcp_allow_mismatched_size

        def create_local_plan(self) -> LoadPlan:
            assert self.metadata is not None
            if self.flatten_state_dict:
                # To support checkpoints that are saved before v2.4, we have to
                # differentiate if the missing keys are due to old checkpoints.
                # The contracts are:
                # 1. There are 3 cases when we found a missing key.
                #    1.1 Actual missing key, but allow_partial_load is False
                #    1.2 Actual missing key, but allow_partial load is True
                #    1.3 Old checkpoint, but allow_partial_load is False
                #    1.4 Old checkpoint, but allow_partial_load is True
                # 2. If we found a missing key, we first convert the keys back to
                #    the key format of v2.3
                # 3. If the previous missing keys are in the v2.3 keys, we assume
                #    this is a old checkpoint.
                # 4. Pass the state_dict to `create_default_local_load_plan()`,
                #    which has the logic to check missing for allow_partial_load.
                # So for 1.2 and 1.4 cases, we delegate allow_partial_load check to
                # `create_default_local_load_plan()`. The logic here is to determine
                # whether the checkpoint belong to 2.3 (or before) or 2.4 (or after).
                current_keys = set(self.state_dict.keys())
                load_keys = set(self.metadata.state_dict_metadata.keys())
                missing_keys = load_keys - current_keys
                if missing_keys:
                    _version._derived_version = "2_3"
                    old_state_dict, old_mappings = flatten_state_dict(self.original_state_dict)
                    old_keys = set(old_state_dict.keys())
                    if old_keys & missing_keys:
                        self.state_dict, self.mappings = old_state_dict, old_mappings
                    # _derived_version is only used by flatten_state_dict now.
                    # Set it back to None so that later we can save to a new version.
                    _version._derived_version = None

            return create_default_local_load_plan(
                self.state_dict,
                self.metadata,
                not self.allow_partial_load,
                getattr(self, "dcp_allow_mismatched_size", False),
            )

except ImportError as e:
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

    log.warning(f"PyTorch checkpoint compatibility planner unavailable: {e}")


StateDictItemPath = namedtuple("StateDictItemPath", ["state_dict", "save_path"])


class ValidatingLoadPlanner(DefaultLoadPlanner):
    """Validate method roles inside DCP's synchronized planning phase."""

    def __init__(self, metadata_validator, **kwargs):
        super().__init__(**kwargs)
        self.metadata_validator = metadata_validator

    def set_up_planner(self, state_dict, metadata=None, is_coordinator=False):
        if metadata is not None:
            self.metadata_validator(metadata)
        return super().set_up_planner(state_dict, metadata, is_coordinator)


def strip_unpicklable(value: Any) -> Any:
    """Normalize optimizer metadata without probing every leaf via pickle."""
    # OmegaConf containers may carry module references; optimizer metadata only
    # needs plain Python containers.
    if isinstance(value, DictConfig):
        value = dict(value)
    elif isinstance(value, ListConfig):
        value = list(value)
    if isinstance(value, (types.ModuleType, nn.Module)):
        return None
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            item = strip_unpicklable(item)
            if item is not None:
                cleaned[key] = item
        return cleaned
    if isinstance(value, list):
        return [cleaned for item in value if (cleaned := strip_unpicklable(item)) is not None]
    if isinstance(value, tuple):
        return tuple(cleaned for item in value if (cleaned := strip_unpicklable(item)) is not None)
    return value


# (qsh 2025-01-01) the design is from https://github.com/pytorch/torchtitan/blob/1060feacc1b51cb6b339a04e53a5243b8466552b/torchtitan/checkpoint.py
# we recreate wrapper when needed instead of creating one from the beginning.
# to people who find it difficult to digest the code, official tutorial for torch dcp may be helpful


class ModelWrapper(Stateful):
    """Wrapper for model state dict handling"""

    def __init__(
        self,
        model: Union[nn.Module, List[nn.Module]],
        load_ema_to_reg: bool = False,
        strict: bool = False,
    ):
        self.model = [model] if isinstance(model, nn.Module) else model
        self.load_ema_to_reg = load_ema_to_reg
        self.strict = strict

    def checkpoint_metadata_validator(self):
        """Return an optional role check for DCP's metadata planning step."""
        # EMA-to-regular explicitly selects only the stored EMA branch. Other
        # checkpoint roles are intentionally outside this requested subset.
        if not self.strict or self.load_ema_to_reg:
            return None
        for model in self.model:
            validate = getattr(model, "validate_checkpoint_state_keys", None)
            if callable(validate):
                return self.validate_checkpoint_metadata
        return None

    def validate_checkpoint_metadata(self, metadata) -> None:
        """Check original source roles without performing separate metadata I/O."""
        if not self.strict or self.load_ema_to_reg:
            return
        for model in self.model:
            validate = getattr(model, "validate_checkpoint_state_keys", None)
            if callable(validate):
                validate(metadata.state_dict_metadata.keys())

    def state_dict(self) -> Dict[str, Any]:
        # Transformer Engine attention modules may expose ``._extra_state``
        # entries containing live Python/module objects.  They are runtime
        # caches, not trainable state; the custom load planner already ignores
        # these keys.  Excluding them on save keeps DCP from attempting to
        # pickle an unserializable module while preserving model parameters.
        _state_dict = {
            k: v
            for sd in map(get_model_state_dict, self.model)
            for k, v in sd.items()
            if not k.endswith("._extra_state")
        }
        if self.load_ema_to_reg:
            assert not self.model[0].config.ema.enabled, "EMA is enabled, can not load EMA weights to regular model weights"
            all_keys = list(_state_dict.keys())
            for k in all_keys:
                if k.startswith("net."):
                    _state_dict[k.replace("net.", "net_ema.")] = _state_dict.pop(k)
                else:
                    _state_dict.pop(k)
        return _state_dict

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if self.load_ema_to_reg:
            assert not self.model[0].config.ema.enabled, "EMA is enabled, can not load EMA weights to regular model weights"
            all_keys = list(state_dict.keys())
            assert all(k.startswith("net_ema.") for k in all_keys), "All keys must start with net_ema."
            for k in all_keys:
                state_dict[k.replace("net_ema.", "net.")] = state_dict.pop(k)
        func = functools.partial(
            set_model_state_dict,
            model_state_dict=state_dict,
            options=StateDictOptions(strict=self.strict),
        )
        list(map(func, self.model))


class OptimizerWrapper(Stateful):
    def __init__(
        self,
        model: Union[nn.Module, List[nn.Module]],
        optim: Union[torch.optim.Optimizer, List[torch.optim.Optimizer]],
    ) -> None:
        self.model = [model] if isinstance(model, nn.Module) else model
        self.optim = [optim] if isinstance(optim, torch.optim.Optimizer) else optim

    def state_dict(self) -> Dict[str, Any]:
        for optim in self.optim:
            if hasattr(optim, "initialize_state"):
                optim.initialize_state()
        func = functools.partial(
            get_optimizer_state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        return {k: v for sd in map(func, self.model, self.optim) for k, v in sd.items()}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        for optim in self.optim:
            if hasattr(optim, "initialize_state"):
                optim.initialize_state()
        func = functools.partial(
            set_optimizer_state_dict,
            optim_state_dict=state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        list(map(func, self.model, self.optim))

    def load_from_reader(self, storage_reader, planner=None) -> Dict[str, Any]:
        """Load strict v2 state, with a narrowly scoped legacy migration.

        Old rank-local moment checkpoints cannot be safely resharded: reject
        shape mismatches instead of silently loading rank zero into every shard.
        """
        state = self.state_dict()
        metadata = storage_reader.read_metadata().state_dict_metadata
        defaults = {}
        # Older saves pass optimizer metadata through strip_unpicklable,
        # which removes None-valued Adam/AdamW execution options. Restore
        # only those absent nullable options; saved values and required
        # optimizer metadata must still go through the strict DCP planner.
        for key in list(state):
            if (
                key.startswith("param_groups.")
                and key.rsplit(".", 1)[-1] in {"foreach", "fused"}
                and state[key] is None
                and key not in metadata
            ):
                defaults[key] = state.pop(key)
        versions = [key for key in state if key.endswith(".fused_adam_state_version")]
        for key in state:
            if key.startswith("param_groups."):
                version_key = key.rsplit(".", 1)[0] + ".fused_adam_state_version"
                if version_key in metadata and key not in metadata:
                    raise ValueError(f"Incomplete FusedAdam v2 checkpoint: missing {key}")
        for version_key in versions:
            name = version_key[len("param_groups."):-len(".fused_adam_state_version")]
            for field in ("exp_avg", "exp_avg_sq", "master_param"):
                key = f"state.{name}.{field}"
                if version_key in metadata and key in state and key not in metadata:
                    raise ValueError(f"Incomplete FusedAdam v2 checkpoint: missing {key}")
                if key in state and key in metadata and tuple(metadata[key].size) != tuple(state[key].shape):
                    raise ValueError(
                        f"FusedAdam checkpoint shape mismatch for {key}; legacy "
                        "rank-local shards cannot be restored faithfully. Load "
                        "model weights only (load_training_state=False)."
                    )
        legacy_versions = [key for key in versions if key not in metadata]
        if legacy_versions and len(legacy_versions) != len(versions):
            raise ValueError("Incomplete FusedAdam checkpoint version metadata")
        if legacy_versions:
            # Match parameters via the flattened optimizer group entries, not
            # model names: shared/tied parameters can have canonicalized FQNs.
            for version_key in legacy_versions:
                name = version_key[len("param_groups."):-len(".fused_adam_state_version")]
                prefix = f"state.{name}."
                moment_keys = [prefix + field for field in ("exp_avg", "exp_avg_sq")]
                present = [key in metadata for key in moment_keys]
                if any(present) and not all(present):
                    raise ValueError(f"Incomplete legacy FusedAdam moment pair: {name}")
                for key in moment_keys:
                    if key not in metadata:
                        defaults[key] = torch.zeros_like(state.pop(key))
                master_key = prefix + "master_param"
                if master_key in state and master_key not in metadata:
                    # Refresh from the already-restored model even on hot load.
                    defaults[master_key] = None
                    state.pop(master_key)
                defaults[version_key] = state.pop(version_key)
            if any(value is None for value in defaults.values()):
                from method.runtime.fused_adam_dtensor import FusedAdam

                for optim in self.optim:
                    if isinstance(optim, FusedAdam) and optim.master_weights:
                        for group in optim.param_groups:
                            for p in group["params"]:
                                optim.state[p]["master_param"].copy_(p.detach())
                fresh = self.state_dict()
                defaults = {key: fresh[key] if value is None else value for key, value in defaults.items()}
            warnings.warn(
                "Loading legacy FusedAdam state: missing FP32 masters use model "
                "weights and unused moments start at zero; this is not an exact "
                "resume.",
                stacklevel=2,
            )
        # DCP intentionally omits state for frozen parameters. Remove only
        # target entries absent from metadata; trainable omissions still fail
        # in FusedAdam.load_state_dict below, preserving strict corruption
        # detection while allowing frozen-parameter checkpoints.
        for key in list(state):
            if key.startswith("state.") and key not in metadata:
                state.pop(key)
        dcp.load(state, storage_reader=storage_reader, planner=planner)
        state.update(defaults)
        self.load_state_dict(state)
        return state


class DistributedCheckpointer:
    KEYS_TO_SAVE = ["model", "optim", "scheduler", "trainer"]

    def __init__(
        self,
        config_checkpoint: CheckpointConfig,
        config_job: JobConfig,
        callbacks: Optional[callback.CallBackGroup] = None,
    ):
        self.config_checkpoint = config_checkpoint
        # Set the callback functions.
        self.callbacks = callbacks
        # Set checkpoint directory.
        self._local_dirname = os.path.join(config_job.path_local, "checkpoints")

        self.strict_resume = config_checkpoint.strict_resume
        self.load_path = config_checkpoint.load_path or None
        self.prefer_load_path = config_checkpoint.prefer_load_path
        self.load_training_state = config_checkpoint.load_training_state
        self.only_load_scheduler_state = config_checkpoint.only_load_scheduler_state
        self.keys_not_to_resume = config_checkpoint.keys_not_to_resume

        # Distributed checkpoint writes are deliberately synchronous. DCP still
        # writes rank-local shards in parallel without a second process group.

    def keys_to_resume_during_load(self) -> Tuple[Set, Union[str, None]]:
        latest_checkpoint_file = (
            None
            if self.prefer_load_path and self.load_path
            else self._read_latest_checkpoint_file()
        )

        resume_keys = []

        if latest_checkpoint_file is not None:
            # 1. Resume training from latest_checkpoint.txt under the same name.
            checkpoint_path = os.path.join(self.load_dirname, latest_checkpoint_file)
            resume_keys.extend(self.KEYS_TO_SAVE)
        else:
            if self.load_path:
                # 2. Load the module weights specified by config_checkpoint.path.
                checkpoint_path = self.load_path

                if self.load_training_state:
                    resume_keys.extend(self.KEYS_TO_SAVE)
                else:
                    resume_keys.append("model")
                    if self.only_load_scheduler_state:
                        resume_keys.append("scheduler")
            else:
                checkpoint_path = None
        if len(self.keys_not_to_resume) > 0:
            for key in self.keys_not_to_resume:
                assert key in self.KEYS_TO_SAVE, f"Invalid key to resume: {key} not in {self.KEYS_TO_SAVE}"
            resume_keys = [key for key in resume_keys if key not in self.keys_not_to_resume]
        return set(resume_keys), checkpoint_path

    def _make_load_planner(self, model_wrapper=None):
        if self.strict_resume and self.config_checkpoint.dcp_allow_mismatched_size:
            raise ValueError(
                "strict_resume=True is incompatible with "
                "dcp_allow_mismatched_size=True"
            )
        validator = (
            model_wrapper.checkpoint_metadata_validator()
            if model_wrapper is not None else None
        )
        if validator is None:
            planner = DefaultLoadPlanner(allow_partial_load=not self.strict_resume)
        else:
            planner = ValidatingLoadPlanner(
                metadata_validator=validator,
                allow_partial_load=not self.strict_resume,
            )
        if (
            not self.strict_resume
            and hasattr(planner, "set_partial_channel_weight")
        ):
            planner.set_partial_channel_weight(
                self.config_checkpoint.dcp_allow_mismatched_size
            )
        return planner

    @misc.timer("checkpoint loading")
    def load(
        self,
        model: ImaginaireModel,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> int:
        if self.callbacks is not None:
            self.callbacks.on_load_checkpoint_start(model)

        resume_keys, checkpoint_path = self.keys_to_resume_during_load()
        resume_keys = sorted(resume_keys)
        log.critical(f"Resuming ckpt {checkpoint_path} with keys: {resume_keys}")

        iteration = 0

        if checkpoint_path is not None:
            self._check_checkpoint_exists(checkpoint_path)
            for key in resume_keys:
                _model_wrapper = (
                    ModelWrapper(model, strict=self.strict_resume)
                    if key == "model" else None
                )
                load_planner = self._make_load_planner(model_wrapper=_model_wrapper)
                cur_key_ckpt_full_path = os.path.join(checkpoint_path, key)
                storage_reader = self.get_storage_reader(cur_key_ckpt_full_path)
                torch.distributed.barrier()
                if key == "model":
                    _state_dict = _model_wrapper.state_dict()
                    dcp.load(
                        _state_dict,
                        storage_reader=storage_reader,
                        planner=load_planner,
                    )
                    _model_wrapper.load_state_dict(_state_dict)
                elif key == "optim":
                    _optim_wrapper = OptimizerWrapper(model, optimizer)
                    _state_dict = _optim_wrapper.load_from_reader(storage_reader, load_planner)
                elif key == "scheduler":
                    _state_dict = scheduler.state_dict()
                    dcp.load(
                        _state_dict,
                        storage_reader=storage_reader,
                        planner=load_planner,
                    )
                    scheduler.load_state_dict(_state_dict)
                elif key == "trainer":
                    _state_dict = {
                        "grad_scaler": grad_scaler.state_dict(),
                        "iteration": iteration,
                    }
                    dcp.load(
                        _state_dict,
                        storage_reader=storage_reader,
                        planner=load_planner,
                    )
                    grad_scaler.load_state_dict(_state_dict["grad_scaler"])
                    iteration = _state_dict["iteration"]
                else:
                    raise ValueError(f"Invalid key: {key}. not support to resume.")
            if self.callbacks is not None:
                self.callbacks.on_load_checkpoint(model, state_dict=_state_dict)
            log.critical(f"Loaded checkpoint from {checkpoint_path} in iteration {iteration}")
        else:
            log.info("Training from scratch.")
        torch.cuda.empty_cache()

        if self.callbacks is not None:
            self.callbacks.on_load_checkpoint_end(model, iteration=iteration, checkpoint_path=checkpoint_path)
        return iteration

    def get_storage_writer(self, checkpoint_path: str) -> FileSystemWriter:
        return FileSystemWriter(path=checkpoint_path)

    def get_storage_reader(self, checkpoint_path: str) -> FileSystemReader:
        return FileSystemReader(checkpoint_path)

    def save_state_dict(self, to_save_dict: Dict[str, Tuple[Any, str]], checkpoint_file: str) -> None:
        for k, (v, full_checkpoint_path) in to_save_dict.items():
            storage_writer = self.get_storage_writer(full_checkpoint_path)
            dcp.save(
                v,
                storage_writer=storage_writer,
                planner=DefaultSavePlanner(dedup_save_to_lowest_rank=True),
            )

        # DCP has completed its distributed writes on every rank. Only rank 0
        # publishes the pointer file, then propagates any failure to every rank.
        self._publish_latest_checkpoint(checkpoint_file)
        log.critical(
            f"Saved checkpoint to {os.path.join(self.save_dirname, checkpoint_file)}",
            rank0_only=True,
        )

    def save(
        self,
        model: ImaginaireModel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int,
    ) -> None:
        """Save network weights, optimizer parameters, scheduler parameters to a checkpoint.

        Args:
            model (ImaginaireModel): The PyTorch model.
            optimizer (torch.optim.Optimizer): The model optimizer.
            scheduler (torch.optim.lr_scheduler.LRScheduler): The optimization scheduler.
            grad_scaler (torch.amp.GradScaler): The gradient scaler (for mixed precision training).
            iteration (int): Current iteration number.
        """
        if self.callbacks is not None:
            self.callbacks.on_save_checkpoint_start(model, iteration)

        checkpoint_file = f"iter_{iteration:09}"
        to_save_dict = {
            "model": ModelWrapper(model).state_dict(),
            "optim": OptimizerWrapper(model, optimizer).state_dict(),
            "scheduler": scheduler.state_dict(),
            "trainer": {
                "grad_scaler": grad_scaler.state_dict(),
                "iteration": iteration,
            },
        }
        for k in to_save_dict.keys():
            output_dirname = os.path.join(self.save_dirname, f"iter_{iteration:09}/{k}")
            to_save_dict[k] = (to_save_dict[k], output_dirname)

        if self.callbacks is not None:
            self.callbacks.on_save_checkpoint(model, state_dict=to_save_dict)

        start_time = time.monotonic()
        try:
            self.save_state_dict(to_save_dict, checkpoint_file)
        except Exception:
            raise
        else:
            if self.callbacks is not None:
                self.callbacks.on_save_checkpoint_success(
                    iteration=iteration,
                    elapsed_time=time.monotonic() - start_time,
                )
        finally:
            if self.callbacks is not None:
                self.callbacks.on_save_checkpoint_end(model=None, iteration=iteration)

    def finalize(self) -> None:
        return None

    @property
    def save_dirname(self):
        return self._local_dirname

    @property
    def load_dirname(self):
        return self._local_dirname

    def _read_latest_checkpoint_file(self) -> str | None:
        """Get the file name of the latest saved checkpoint. If it doesn't exist, return None.

        Returns:
            checkpoint_file (str | None): file name of the latest saved checkpoint.
        """
        checkpoint_file = None
        checkpoint_path = os.path.join(self.load_dirname, "latest_checkpoint.txt")
        if easy_io.exists(checkpoint_path):
            checkpoint_file = easy_io.load(checkpoint_path).strip()

        return checkpoint_file

    def _write_latest_checkpoint_file(self, checkpoint_file: str) -> None:
        """Track the file name of the latest saved checkpoint.

        Args:
            checkpoint_file (str): file name of the latest saved checkpoint.
        """
        content = f"{checkpoint_file}\n"
        checkpoint_path = os.path.join(self.save_dirname, "latest_checkpoint.txt")
        easy_io.dump(content, checkpoint_path)

    def _publish_latest_checkpoint(self, checkpoint_file: str) -> None:
        """Publish the latest pointer once and propagate failures to all ranks."""
        pointer_error = None
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            try:
                self._write_latest_checkpoint_file(checkpoint_file)
            except Exception as exc:
                pointer_error = f"{type(exc).__name__}: {exc}"
        if torch.distributed.is_initialized():
            errors: list[str | None] = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(errors, pointer_error)
            pointer_error = next((error for error in errors if error is not None), None)
        if pointer_error is not None:
            raise RuntimeError(f"failed to publish latest checkpoint: {pointer_error}")

    def _check_checkpoint_exists(self, checkpoint_path: str) -> None:
        """If the file checkpoint_path does not exist, raise an error.

        Args:
            checkpoint_path (str): full path to the checkpoint.
        """
        if not easy_io.exists(checkpoint_path):
            raise FileNotFoundError(f"File not found (object store): {checkpoint_path}")
