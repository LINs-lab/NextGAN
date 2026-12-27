"""Shared Wan rollout, conditioning, representation and decoder lifecycle."""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Any, Dict, Sequence

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    set_model_state_dict,
)
from torch.distributed.tensor import DTensor

from third_party.imaginaire.lazy_config import LazyDict, instantiate as lazy_instantiate
from method.models.wan_base import WanBase
from third_party.imaginaire.utils import log
from third_party.imaginaire.utils.easy_io import easy_io
from method.backbones.lora import (
    LoRAConfig,
    inject_lora,
    initialize_lora_weights,
    lora_disabled,
)
from method.conditioning import DataType, TextCondition
from method.representations.latent_dit import validate_latent_layers
from method.runtime.context_parallel import broadcast_tensors
from method.runtime.dtensor_helper import (
    broadcast_unsharded_model_states,
)
from method.runtime.fsdp_helper import hsdp_device_mesh
from method.runtime.optim_instantiate_dtensor import get_base_scheduler
from method.runtime.latent_features import pool_latent_features, pooled_token_grid
from method.runtime.decoder import (
    LocalTokenizerDecoderBackend,
    RecomputePipelineDecoderBackend,
    VideoDecoderBackend,
    WanDecoderInputTransform,
    build_wan_recompute_pipeline_backend,
)

try:
    from megatron.core import parallel_state
except ImportError:  # Import-only unit tests can run without Megatron.
    parallel_state = None


@dataclass(frozen=True)
class RolloutArtifacts:
    output: torch.Tensor
    trajectory: list[torch.Tensor]
    pre_final_latent: torch.Tensor
    final_noise: torch.Tensor


@dataclass(frozen=True)
class FinalStepPrediction:
    output: torch.Tensor


def _validate_decoder_parallel_config(config: Any) -> None:
    stages = config.decoder_pipeline_stages
    temporal_chunk_size = config.decoder_pipeline_temporal_chunk_size
    input_shape = config.decoder_pipeline_input_shape
    cuts = config.decoder_pipeline_cuts
    if isinstance(stages, bool) or not isinstance(stages, int) or stages < 1:
        raise ValueError("decoder_pipeline_stages must be a positive integer")
    if (
        isinstance(temporal_chunk_size, bool)
        or not isinstance(temporal_chunk_size, int)
        or temporal_chunk_size < 0
    ):
        raise ValueError(
            "decoder_pipeline_temporal_chunk_size must be a non-negative integer"
        )
    if input_shape is not None:
        try:
            shape_values = tuple(input_shape)
        except TypeError:
            shape_values = ()
        if len(shape_values) != 5 or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 1
            for size in shape_values
        ):
            raise ValueError(
                "decoder_pipeline_input_shape must contain five positive integers"
            )
    if stages > 1 and input_shape is None:
        raise ValueError(
            "decoder_pipeline_input_shape is required when decoder_pipeline_stages>1"
        )
    if cuts is not None:
        try:
            cuts = tuple(cuts)
        except TypeError as exc:
            raise ValueError("decoder_pipeline_cuts must be an integer sequence") from exc
        if len(cuts) != stages - 1 or any(
            isinstance(cut, bool) or not isinstance(cut, int) for cut in cuts
        ):
            raise ValueError(
                "decoder_pipeline_cuts must contain stages-1 integer boundaries"
            )
        if tuple(sorted(set(cuts))) != cuts or any(cut < 1 for cut in cuts):
            raise ValueError("decoder_pipeline_cuts must be strictly increasing and positive")
    if stages == 1 and temporal_chunk_size != 0:
        raise ValueError(
            "decoder_pipeline_temporal_chunk_size requires pipeline stages>1"
        )


@dataclass
class WanRepresentationConfig:
    net: LazyDict
    tokenizer: LazyDict
    conditioner: LazyDict
    matchers: list[dict[str, Any]]
    pretrained_dcp: str = ""
    unconditional_embedding_path: str = ""
    precision: str = "bfloat16"
    fsdp_shard_size: int = 1
    rcm_sigma_max: float = 80.0
    rcm_mid_timesteps: tuple[float, ...] = (1.3, 1.0, 0.6)
    rcm_train_time_mean: float = 0.0
    rcm_train_time_std: float = 1.6
    max_simulation_steps: int = 4
    guidance_scale: float = 1.0
    input_latents_normalized: bool = True
    decoder_pipeline_stages: int = 1
    decoder_pipeline_temporal_chunk_size: int = 0
    decoder_pipeline_cuts: tuple[int, ...] | None = None
    decoder_pipeline_input_shape: tuple[int, int, int, int, int] | None = None
    tracker_lr: float = 1.0e-3
    tracker_weight_decay: float = 0.0
    latent_feature_spatial_pool: tuple[int, int] = (1, 1)
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    def __post_init__(self) -> None:
        if self.max_simulation_steps < 1:
            raise ValueError("max_simulation_steps must be positive")
        if self.guidance_scale != 1.0 and not self.unconditional_embedding_path:
            raise ValueError(
                "guidance_scale != 1 requires unconditional_embedding_path"
            )
        _validate_decoder_parallel_config(self)


class WanRepresentationModel(WanBase):
    """Shared Wan/video lifecycle without method-specific loss semantics."""

    representation_module_name = "matchers"
    auxiliary_optimizer_name = "tracker"

    def _auxiliary_optimizer_class(self):
        return torch.optim.AdamW
    shard_representation_trackers = True

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.fsdp_device_mesh = (
            hsdp_device_mesh(sharding_group_size=config.fsdp_shard_size)
            if config.fsdp_shard_size > 1
            else None
        )
        self.tokenizer = lazy_instantiate(config.tokenizer)
        object.__setattr__(
            self,
            "_decoder_backend",
            LocalTokenizerDecoderBackend(self.tokenizer),
        )
        self.conditioner = lazy_instantiate(config.conditioner)
        self.conditioner.requires_grad_(False).eval()
        self.net = self._build_net(config.net)
        if config.pretrained_dcp:
            # Load the pretrained Wan base and original output head; a full
            # training checkpoint may restore the current student afterwards.
            self._load_base_dcp(config.pretrained_dcp)
        self.unconditional_text_embedding = self._load_unconditional_embedding(
            config.unconditional_embedding_path
        )
        representation_fields = self._build_representation_fields(
            config, torch.device("cuda")
        )
        setattr(self, self.representation_module_name, representation_fields)
        self._initialize_trackers()
        self._configure_context_parallel()
        self.optimizer_dict: dict[str, torch.optim.Optimizer] = {}
        self.scheduler_dict: dict[str, torch.optim.lr_scheduler.LRScheduler] = {}

    def _build_representation_fields(
        self, config: Any, device: torch.device
    ) -> nn.ModuleList:
        raise NotImplementedError("Subclasses must build their representation fields")

    @property
    def representation_fields(self) -> nn.ModuleList:
        return getattr(self, self.representation_module_name)

    def _auxiliary_optimizer_kwargs(self) -> dict[str, Any]:
        return {
            "lr": float(self.config.tracker_lr),
            "weight_decay": float(self.config.tracker_weight_decay),
            "betas": (0.9, 0.999),
        }

    def _load_unconditional_embedding(self, path: str) -> torch.Tensor | None:
        if not path:
            return None
        embedding = easy_io.load(path, map_location="cpu")
        if not isinstance(embedding, torch.Tensor):
            raise TypeError(
                "unconditional embedding must be a torch.Tensor, "
                f"got {type(embedding).__name__}"
            )
        if embedding.ndim == 2:
            embedding = embedding.unsqueeze(0)
        expected_shape = (1, int(self.net.text_len), int(self.net.text_dim))
        if tuple(embedding.shape) != expected_shape:
            raise ValueError(
                "unconditional embedding shape mismatch: "
                f"expected {expected_shape}, got {tuple(embedding.shape)}"
            )
        if not torch.isfinite(embedding).all():
            raise ValueError("unconditional embedding contains non-finite values")
        if not torch.any(embedding != 0):
            raise ValueError("unconditional embedding must not be all zero")
        return embedding.to(**self.tensor_kwargs)

    def _build_net(self, net_config: LazyDict) -> nn.Module:
        def prepare_weights(net):
            matched = inject_lora(net, self.config.lora)
            if self.config.lora.enabled:
                log.info(f"Injected LoRA into {len(matched)} modules")

        def initialize_weights(net):
            if self.config.lora.enabled:
                initialize_lora_weights(net)

        net = self.build_wan_network(
            net_config,
            before_shard=prepare_weights,
            after_init=initialize_weights,
        )
        if self.fsdp_device_mesh is not None:
            for name, parameter in net.named_parameters():
                if not isinstance(parameter, DTensor):
                    raise TypeError(f"FSDP parameter {name} is not a DTensor")
        return net

    @staticmethod
    def _base_checkpoint_key(target_key: str) -> str:
        return target_key.replace(".base.weight", ".weight").replace(
            ".base.bias", ".bias"
        )

    def _load_base_dcp(self, checkpoint_path: str) -> None:
        """Load an ordinary RCM Wan DCP into a pre-FSDP-injected LoRA model."""
        storage_reader = FileSystemReader(checkpoint_path)
        checkpoint_metadata = storage_reader.read_metadata().state_dict_metadata
        checkpoint_keys = checkpoint_metadata.keys()
        prefix = (
            "net_ema"
            if any(key.startswith("net_ema.") for key in checkpoint_keys)
            else "net"
        )
        target_state = get_model_state_dict(self.net)
        base_target_state = collections.OrderedDict(
            (key, value)
            for key, value in target_state.items()
            if not key.endswith(("lora_A", "lora_B"))
        )
        target_to_checkpoint = {
            key: f"{prefix}.{self._base_checkpoint_key(key)}"
            for key in base_target_state
        }
        expected_checkpoint_keys = set(target_to_checkpoint.values())
        actual_checkpoint_keys = {
            key for key in checkpoint_keys if key.startswith(f"{prefix}.")
        }
        missing = sorted(expected_checkpoint_keys - actual_checkpoint_keys)
        unexpected = sorted(actual_checkpoint_keys - expected_checkpoint_keys)
        shape_mismatches = []
        for target_key, checkpoint_key in target_to_checkpoint.items():
            if checkpoint_key not in checkpoint_metadata:
                continue
            checkpoint_shape = tuple(checkpoint_metadata[checkpoint_key].size)
            target_shape = tuple(base_target_state[target_key].shape)
            if checkpoint_shape != target_shape:
                shape_mismatches.append(
                    (checkpoint_key, checkpoint_shape, target_shape)
                )
        if missing or unexpected or shape_mismatches:
            raise ValueError(
                "Base Wan checkpoint does not match the configured model: "
                f"missing={missing[:8]}, unexpected={unexpected[:8]}, "
                f"shape_mismatches={shape_mismatches[:8]}"
            )
        source_state = collections.OrderedDict()
        for target_key, checkpoint_key in target_to_checkpoint.items():
            if checkpoint_key not in source_state:
                source_state[checkpoint_key] = base_target_state[target_key]
        torch.distributed.checkpoint.load(
            source_state,
            storage_reader=storage_reader,
            planner=DefaultLoadPlanner(allow_partial_load=False),
        )
        loaded = collections.OrderedDict(target_state)
        for target_key, checkpoint_key in target_to_checkpoint.items():
            loaded[target_key] = source_state[checkpoint_key]
        set_model_state_dict(
            self.net, loaded, options=StateDictOptions(strict=True)
        )
        log.info(f"Loaded base Wan checkpoint from {checkpoint_path}")

    def _initialize_trackers(self) -> None:
        for matcher in self.representation_fields:
            matcher.representor.requires_grad_(False).eval()
            binder = getattr(matcher.representor, "bind_model", None)
            if binder is not None:
                # Latent-DiT representors reuse this model's Wan base weights;
                # bind metadata without registering a second module tree.
                binder(self.net)
            matcher.init_tracker(text_dim=int(self.net.text_dim))
            # Stateless latent-DiT representors have no parameters from which
            # init_tracker can infer CUDA. Move before the NCCL state broadcast.
            matcher.tracker.to(device=self.tensor_kwargs["device"])
            if self.fsdp_device_mesh is not None and self.shard_representation_trackers:
                broadcast_unsharded_model_states(
                    matcher.tracker, self.fsdp_device_mesh
                )
                fully_shard(
                    matcher.tracker,
                    mesh=self.fsdp_device_mesh,
                    mp_policy=MixedPrecisionPolicy(reduce_dtype=torch.float32),
                    reshard_after_forward=True,
                )

    def _configure_context_parallel(self) -> None:
        group = None
        if parallel_state is not None and parallel_state.is_initialized():
            group = parallel_state.get_context_parallel_group()
        if group is not None and dist.get_world_size(group) > 1:
            self.net.enable_context_parallel(group)
        else:
            self.net.disable_context_parallel()

    def init_optimizer_scheduler(
        self, optimizer_config: LazyDict, scheduler_config: LazyDict
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        student_optimizer = lazy_instantiate(optimizer_config, model=self.net)
        student_scheduler = get_base_scheduler(
            student_optimizer, self, scheduler_config
        )
        self.optimizer_dict = {"net": student_optimizer}
        self.scheduler_dict = {"net": student_scheduler}
        auxiliary_parameters = [
            parameter
            for matcher in self.representation_fields
            for parameter in matcher.tracker.parameters()
            if parameter.requires_grad
        ]
        if auxiliary_parameters:
            auxiliary_optimizer = self._auxiliary_optimizer_class()(
                auxiliary_parameters,
                **self._auxiliary_optimizer_kwargs(),
            )
            auxiliary_schedule = lazy_instantiate(scheduler_config)
            optimizer_name = self.auxiliary_optimizer_name
            self.optimizer_dict[optimizer_name] = auxiliary_optimizer
            self.scheduler_dict[optimizer_name] = torch.optim.lr_scheduler.LambdaLR(
                auxiliary_optimizer, lr_lambda=auxiliary_schedule.schedule
            )
        return student_optimizer, student_scheduler

    def get_optimizers(self, iteration: int) -> list[torch.optim.Optimizer]:
        del iteration
        return list(self.optimizer_dict.values())

    def get_lr_schedulers(
        self, iteration: int
    ) -> list[torch.optim.lr_scheduler.LRScheduler]:
        del iteration
        return list(self.scheduler_dict.values())

    def model_dict(self) -> Dict[str, nn.Module]:
        result: Dict[str, nn.Module] = {"net": self.net}
        optimizer_name = self.auxiliary_optimizer_name
        if optimizer_name in self.optimizer_dict:
            result[optimizer_name] = self.representation_fields
        return result

    def on_train_start(
        self, memory_format: torch.memory_format = torch.preserve_format
    ) -> None:
        self.configure_decoder_parallel()
        self.net.to(memory_format=memory_format, **self.tensor_kwargs)

    def train(self, mode: bool = True):
        """Keep frozen conditioning and representation modules deterministic."""
        super().train(mode)
        self.conditioner.eval()
        if isinstance(self.tokenizer, nn.Module):
            self.tokenizer.eval()
        for representation in self.representation_fields:
            representation.representor.eval()
        return self



    def _synchronized_seed(self, device: torch.device) -> int:
        seed = torch.randint(
            0,
            torch.iinfo(torch.int64).max,
            (),
            device=device,
            dtype=torch.int64,
        )
        cp_group = self.get_context_parallel_group()
        if cp_group is not None and cp_group.size() > 1:
            source = min(dist.get_process_group_ranks(cp_group))
            dist.broadcast(seed, src=source, group=cp_group)
        return int(seed.item())

    @staticmethod
    def _generator(device: torch.device, seed: int) -> torch.Generator:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        return generator

    def _synchronized_randn_like(self, like: torch.Tensor) -> torch.Tensor:
        generator = self._generator(
            like.device, self._synchronized_seed(like.device)
        )
        return torch.randn(
            like.shape,
            device=like.device,
            dtype=like.dtype,
            generator=generator,
        )

    def _sigma(self, timestep: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """Return the RF interpolation coefficient represented by Wan time."""
        rf_t = (timestep.float() / 1000.0).clamp(
            min=0.0, max=1.0 - torch.finfo(torch.float32).eps
        )
        return rf_t.to(dtype=like.dtype).reshape(
            (-1,) + (1,) * max(like.ndim - 1, 0)
        )

    def _predict_velocity(
        self,
        noisy: torch.Tensor,
        timestep: torch.Tensor,
        condition: TextCondition,
        projected_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Rollout arithmetic may promote the latent to FP32. Wan parameters are
        # materialized in ``self.precision``, so normalize every network input
        # at this boundary.
        noisy = noisy.to(dtype=self.precision)
        batch = noisy.shape[0]
        # Every frame in an rCM rollout uses the same timestep. Keep the compact
        # [B, 1] form so Wan broadcasts one time embedding instead of
        # materializing identical per-frame/per-token modulation tensors.
        time = timestep.reshape(batch, 1).to(dtype=self.precision)
        kwargs = condition.to_dict()
        if projected_context is not None:
            kwargs["context_B_L_D"] = projected_context
        return self.net(
            x_B_C_T_H_W=noisy,
            timesteps_B_T=time,
            # _prepare_conditioned_batch() and backward_simulation() already
            # synchronize all CP-replicated inputs. Avoid repeating the same
            # full-tensor broadcasts inside every Wan forward. Direct Wan
            # callers retain the backbone's default input synchronization.
            skip_cp_input_broadcast=True,
            **kwargs,
        )

    def _predict_velocity_cfg(
        self, noisy, timestep, condition, uncondition, *,
        condition_context=None, uncondition_context=None,
    ):
        """Predict the Wan output velocity with optional classifier-free guidance."""
        def call(head_condition, context):
            if context is None:
                return self._predict_velocity(noisy, timestep, head_condition)
            return self._predict_velocity(noisy, timestep, head_condition, context)
        scale = self.config.guidance_scale
        if scale == 1.0:
            return call(condition, condition_context)
        if uncondition is None:
            raise ValueError("guidance_scale != 1 requires an unconditional condition")
        velocity_uncond = call(uncondition, uncondition_context)
        velocity_cond = call(condition, condition_context)
        return velocity_uncond + scale * (velocity_cond - velocity_uncond)


    def _predict_x0(
        self,
        noisy: torch.Tensor,
        timestep: torch.Tensor,
        condition: TextCondition,
        projected_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if projected_context is None:
            velocity = self._predict_velocity(noisy, timestep, condition).float()
        else:
            velocity = self._predict_velocity(
                noisy, timestep, condition, projected_context
            ).float()
        noisy = noisy.float()
        return noisy - self._sigma(timestep, noisy) * velocity

    def _predict_x0_cfg(
        self,
        noisy: torch.Tensor,
        timestep: torch.Tensor,
        condition: TextCondition,
        uncondition: TextCondition | None,
        condition_context: torch.Tensor | None = None,
        uncondition_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        predict_velocity_cfg = getattr(self, "_predict_velocity_cfg", None)
        if callable(predict_velocity_cfg):
            velocity = predict_velocity_cfg(
                noisy,
                timestep,
                condition,
                uncondition,
                condition_context=condition_context,
                uncondition_context=uncondition_context,
            ).float()
        elif self.config.guidance_scale == 1.0:
            velocity = (
                self._predict_velocity(noisy, timestep, condition)
                if condition_context is None
                else self._predict_velocity(
                    noisy, timestep, condition, condition_context
                )
            ).float()
        else:
            if uncondition is None:
                raise ValueError(
                    "guidance_scale != 1 requires an unconditional condition"
                )
            velocity_uncond = (
                self._predict_velocity(noisy, timestep, uncondition)
                if uncondition_context is None
                else self._predict_velocity(
                    noisy, timestep, uncondition, uncondition_context
                )
            ).float()
            velocity_cond = (
                self._predict_velocity(noisy, timestep, condition)
                if condition_context is None
                else self._predict_velocity(
                    noisy, timestep, condition, condition_context
                )
            ).float()
            velocity = velocity_uncond + self.config.guidance_scale * (
                velocity_cond - velocity_uncond
            )
        noisy = noisy.float()
        output = noisy - self._sigma(timestep, noisy) * velocity
        return output


    def _get_condition_uncondition(
        self, data_batch: dict[str, Any]
    ) -> tuple[TextCondition, TextCondition]:
        condition = self.conditioner(data_batch)
        embedding = condition.crossattn_emb
        if embedding is None:
            raise ValueError("text conditioner did not produce crossattn_emb")
        if self.config.guidance_scale == 1.0:
            return condition, condition
        if self.unconditional_text_embedding is None:
            raise RuntimeError("CFG requires a loaded unconditional embedding")
        uncondition = TextCondition(
            crossattn_emb=self.unconditional_text_embedding.expand(
                embedding.shape[0], -1, -1
            ).contiguous()
        )
        return condition, uncondition

    def _prepare_conditioned_batch(
        self, data_batch: dict[str, Any]
    ) -> tuple[
        torch.Tensor,
        TextCondition,
        TextCondition,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Move cached inputs and synchronize video/text conditioning."""
        clean = self._normalize_cached_latents(
            data_batch["latents"].to(**self.tensor_kwargs)
        )
        data_batch["t5_text_embeddings"] = data_batch[
            "t5_text_embeddings"
        ].to(**self.tensor_kwargs)
        condition, uncondition = self._get_condition_uncondition(data_batch)
        shares_condition = uncondition is condition
        condition = condition.edit_data_type(DataType.VIDEO)
        uncondition = (
            condition
            if shares_condition
            else uncondition.edit_data_type(DataType.VIDEO)
        )

        text = condition.crossattn_emb
        if text is None:
            raise RuntimeError("video condition is missing cross-attention embeddings")
        text_mask = data_batch.get("text_attention_mask")
        if text_mask is None:
            text_mask = torch.any(text != 0, dim=-1)
        else:
            text_mask = text_mask.to(device=clean.device, dtype=torch.bool)

        cp_group = self.get_context_parallel_group()
        if cp_group is not None and cp_group.size() > 1:
            # Batch input shapes may differ across ranks. Exchange their
            # metadata together; VIDEO and the broadcast flag are known here.
            tensors = (clean, text, text_mask)
            if not shares_condition:
                tensors += (uncondition.crossattn_emb,)
            synced = broadcast_tensors(tensors, cp_group)
            clean, text, text_mask = synced[:3]
            condition = replace(condition, crossattn_emb=text, _is_broadcasted=True)
            uncondition = (
                condition if shares_condition
                else replace(uncondition, crossattn_emb=synced[3], _is_broadcasted=True)
            )
        return clean, condition, uncondition, text, text_mask

    def _add_noise(
        self, clean: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        rf_t = self._sigma(timestep, clean)
        return (1.0 - rf_t) * clean + rf_t * noise

    def _simulation_steps(self, iteration: int) -> int:
        return iteration % self.config.max_simulation_steps + 1

    @staticmethod
    def _validation_noise(like: torch.Tensor, iteration: int) -> torch.Tensor:
        generator = torch.Generator(device=like.device)
        generator.manual_seed(17_000 + int(iteration))
        return torch.randn(
            like.shape,
            device=like.device,
            dtype=like.dtype,
            generator=generator,
        )

    def _build_backward_time_trajectory(
        self,
        batch_size: int,
        n_steps: int,
        *,
        device: torch.device,
        trajectory: Sequence[torch.Tensor] | None = None,
        randomize_timesteps: bool = False,
    ) -> list[torch.Tensor]:
        """Build the shared RCM TrigFlow trajectory in Wan's scale."""
        if n_steps < 1:
            raise ValueError(f"n_steps must be at least 1, got {n_steps}")
        if trajectory is not None:
            times = [time.to(device=device, dtype=torch.float32) for time in trajectory]
            if len(times) != n_steps + 1:
                raise ValueError(
                    f"trajectory must contain {n_steps + 1} entries, got {len(times)}"
                )
            return times

        sigma_max = float(getattr(self.config, "rcm_sigma_max", 80.0))
        mid = tuple(getattr(self.config, "rcm_mid_timesteps", (1.3, 1.0, 0.6)))
        if randomize_timesteps:
            # Original RCM training starts from TrigFlow theta=pi/2, i.e.
            # RF time 1 (Wan scale 1000), and samples each later point from p_D while
            # enforcing a monotonically decreasing trajectory.
            current = torch.full((batch_size, 1), 1000.0, device=device)
            result = [current]
            mean = float(getattr(self.config, "rcm_train_time_mean", 0.0))
            std = float(getattr(self.config, "rcm_train_time_std", 1.6))
            for _ in range(n_steps - 1):
                sigma = torch.exp(torch.randn(batch_size, 1, device=device) * std + mean)
                rf = sigma / (sigma + 1.0)
                sampled = rf * 1000.0
                current = torch.minimum(sampled, current)
                current = self.sync(current, tensor_contract="wan.rollout.timestep")
                result.append(current)
            result.append(torch.zeros(batch_size, 1, device=device))
            return result
        if len(mid) < n_steps - 1:
            raise ValueError(
                f"RCM schedule has {len(mid)} intermediate points, "
                f"need {n_steps - 1}"
            )
        trig = [math.atan(sigma_max), *mid[: n_steps - 1], 0.0]
        trig_t = torch.tensor(trig, dtype=torch.float32, device=device)
        rf_t = torch.sin(trig_t) / (torch.cos(trig_t) + torch.sin(trig_t))
        values = rf_t * 1000.0
        return [value.expand(batch_size, 1) for value in values]

    def backward_simulation(
        self,
        condition: TextCondition,
        uncondition: TextCondition | None,
        x_B_C_T_H_W_size: torch.Size | tuple[int, ...],
        n_steps: int,
        with_grad: bool = False,
        *,
        initial_noise: torch.Tensor | None = None,
        initial_noise_is_synchronized: bool = False,
        noise_generator: torch.Generator | None = None,
        rollout_seed: int | None = None,
        trajectory: Sequence[torch.Tensor] | None = None,
        return_artifacts: bool = False,
        randomize_timesteps: bool = False,
    ):
        """rCM backward simulation with RF/Wan re-noising.

        Standard callers generate identical noise locally from a
        CP-synchronized seed. GAN training passes the already-advanced
        generator so every re-noise continues the same random stream.
        """
        if noise_generator is None:
            if rollout_seed is None:
                rollout_seed = self._synchronized_seed(
                    condition.crossattn_emb.device
                )
            noise_generator = self._generator(
                condition.crossattn_emb.device, rollout_seed
            )
        if initial_noise is None:
            initial_noise = torch.randn(
                x_B_C_T_H_W_size,
                device=condition.crossattn_emb.device,
                dtype=self.precision,
                generator=noise_generator,
            )
            initial_noise_is_synchronized = True
        prediction_kwargs: dict[str, torch.Tensor] = {}
        project_text = getattr(getattr(self, "net", None), "project_text", None)
        # FSDP's composable root must execute once before any wrapped child
        # (text_embedding/project_text) is called directly.  Resumed jobs have
        # already initialized that state during checkpoint restore, while a
        # fresh multi-tracker run has not.  Let the first root forward perform
        # its own projection, then cache/reuse the projected context normally.
        can_project_before_root = getattr(
            self, "_wan_root_forward_warmed", False
        )
        if callable(project_text) and can_project_before_root:
            projection_context = torch.enable_grad() if with_grad else torch.no_grad()
            with projection_context:
                prediction_kwargs["condition_context"] = project_text(
                    condition.crossattn_emb
                )
                needs_uncondition_context = (
                    self.config.guidance_scale != 1.0
                )
                if needs_uncondition_context:
                    if uncondition is None:
                        raise ValueError(
                            "guidance_scale != 1 requires an unconditional condition"
                        )
                    prediction_kwargs["uncondition_context"] = project_text(
                        uncondition.crossattn_emb
                    )
        x_B_C_T_H_W = (
            initial_noise
            if initial_noise_is_synchronized
            else self.sync(initial_noise)
        )
        t_traj = self._build_backward_time_trajectory(
            x_B_C_T_H_W.shape[0],
            n_steps,
            device=x_B_C_T_H_W.device,
            trajectory=trajectory,
            randomize_timesteps=randomize_timesteps,
        )
        initial_noise_source = x_B_C_T_H_W
        # Match the RCM Wan evaluator: initialize at the first RF schedule
        # point instead of treating raw Gaussian noise as t=1.
        x_B_C_T_H_W = x_B_C_T_H_W * self._sigma(
            t_traj[0].squeeze(1), x_B_C_T_H_W
        )
        pre_final = None
        # Track the noise that actually produced the current rollout state.
        # Context parallel synchronization may have replaced the caller's
        # initial tensor on non-source ranks.
        noise_source = initial_noise_source
        for step, (t_cur_B_1, t_next_B_1) in enumerate(
            zip(t_traj[:-1], t_traj[1:])
        ):
            if return_artifacts and step == n_steps - 1:
                # The preceding rollout steps are no-grad in GAN training.
                # Expose their final latent so a later generator closure can
                # recompute only this last differentiable step.
                pre_final = x_B_C_T_H_W
            context_fn = (
                torch.enable_grad
                if with_grad and step == n_steps - 1
                else torch.no_grad
            )
            with context_fn():
                x_B_C_T_H_W = self._predict_x0_cfg(
                    x_B_C_T_H_W,
                    t_cur_B_1.squeeze(1),
                    condition,
                    uncondition,
                    **prediction_kwargs,
                )
                x_B_C_T_H_W = x_B_C_T_H_W.float()
                # The call above entered the Wan FSDP root, so subsequent
                # rollout steps may safely invoke project_text directly.
                self._wan_root_forward_warmed = True
            if step < n_steps - 1:
                fresh_noise = torch.randn(
                    x_B_C_T_H_W.shape,
                    device=x_B_C_T_H_W.device,
                    dtype=x_B_C_T_H_W.dtype,
                    generator=noise_generator,
                )
                # Keep the data broadcast for caller-supplied generators.
                # Shape/dtype already match because the rollout input is synced.
                fresh_noise = self.sync(
                    fresh_noise, tensor_contract="wan.rollout.fresh_noise"
                )
                x_B_C_T_H_W = self._add_noise(
                    x_B_C_T_H_W,
                    fresh_noise,
                    t_next_B_1.squeeze(1),
                )
                noise_source = fresh_noise
        if return_artifacts:
            if pre_final is None:
                raise RuntimeError("rollout did not produce a pre-final latent")
            return RolloutArtifacts(
                output=x_B_C_T_H_W,
                trajectory=t_traj,
                pre_final_latent=pre_final,
                final_noise=noise_source,
            )
        return x_B_C_T_H_W, t_traj

    def backward_simulation_from_prefix(
        self,
        condition: TextCondition,
        uncondition: TextCondition | None,
        prefix: torch.Tensor,
        trajectory: Sequence[torch.Tensor],
    ) -> FinalStepPrediction:
        """Recompute only the final differentiable Wan rollout step."""
        if len(trajectory) < 2:
            raise ValueError("trajectory must contain at least two time points")
        prediction_kwargs: dict[str, torch.Tensor] = {}
        project_text = getattr(getattr(self, "net", None), "project_text", None)
        if callable(project_text):
            with torch.enable_grad():
                prediction_kwargs["condition_context"] = project_text(
                    condition.crossattn_emb
                )
                needs_uncondition_context = (
                    self.config.guidance_scale != 1.0
                )
                if needs_uncondition_context:
                    if uncondition is None:
                        raise ValueError(
                            "guidance_scale != 1 requires an unconditional condition"
                        )
                    prediction_kwargs["uncondition_context"] = project_text(
                        uncondition.crossattn_emb
                    )
        with torch.enable_grad():
            output = self._predict_x0_cfg(
                prefix,
                trajectory[-2].squeeze(1),
                condition,
                uncondition,
                **prediction_kwargs,
            ).float()
        return FinalStepPrediction(output=output)

    def _decoder_pipeline_group(self):
        if parallel_state is None or not parallel_state.is_initialized():
            raise RuntimeError(
                "decoder_pipeline_stages>1 requires initialized Megatron parallel state"
            )
        getter = getattr(parallel_state, "get_context_parallel_group", None)
        if getter is None:
            raise RuntimeError("Megatron does not expose get_context_parallel_group()")
        base_group = getter()
        stages = self.config.decoder_pipeline_stages
        base_size = dist.get_world_size(base_group)
        if base_size % stages:
            raise ValueError(
                f"decoder pipeline stages={stages} must divide context group size={base_size}"
            )
        # The decoder pipeline must have a dedicated communicator even when it
        # spans the complete CP group.  Reusing Megatron's CP communicator
        # interleaves the pipeline's ordered P2P and broadcast sequence
        # with Wan attention ALLTOALL operations.  Pipeline stages necessarily
        # enqueue different P2P sequences, so a later CP collective can match a
        # different operation on another rank and deadlock.
        #
        # Every rank must create these process groups in the same global order.
        # The local Megatron CP group is insufficient for this: ranks in the
        # other CP groups would otherwise skip new_group() and deadlock. Gather
        # all CP memberships, deduplicate them, then partition each CP group
        # into contiguous decoder subgroups of `stages` ranks.
        cache = getattr(self, "_decoder_pipeline_subgroups", None)
        if cache is None:
            local_cp_ranks = tuple(dist.get_process_group_ranks(base_group))
            memberships: list[tuple[int, ...] | None] = [None] * dist.get_world_size()
            dist.all_gather_object(memberships, local_cp_ranks)
            cp_groups = sorted({tuple(group) for group in memberships if group is not None})
            cache = {}
            link_cache = {}
            # Keep stage failures bounded even if the NCCL abort hook is not
            # available on a non-NCCL backend. A temporal item should never
            # require minutes of point-to-point progress.
            decoder_group_timeout = timedelta(seconds=300)
            for cp_ranks in cp_groups:
                if len(cp_ranks) % stages:
                    raise ValueError(
                        f"context group {cp_ranks} cannot be partitioned into "
                        f"decoder stages={stages}"
                    )
                for start in range(0, len(cp_ranks), stages):
                    ranks = tuple(cp_ranks[start : start + stages])
                    subgroup = dist.new_group(
                        ranks=list(ranks), timeout=decoder_group_timeout
                    )
                    cache[ranks] = subgroup
                    link_cache[ranks] = tuple(
                        dist.new_group(
                            ranks=[ranks[index], ranks[index + 1]],
                            timeout=decoder_group_timeout,
                        )
                        for index in range(stages - 1)
                    )
            object.__setattr__(self, "_decoder_pipeline_subgroups", cache)
            object.__setattr__(self, "_decoder_pipeline_link_subgroups", link_cache)
        local_rank = dist.get_rank()
        local_cp_ranks = tuple(dist.get_process_group_ranks(base_group))
        offset = local_cp_ranks.index(local_rank)
        subgroup_ranks = tuple(
            local_cp_ranks[(offset // stages) * stages : (offset // stages + 1) * stages]
        )
        return cache[subgroup_ranks]

    def _decoder_pipeline_link_groups(
        self, group: dist.ProcessGroup
    ) -> tuple[dist.ProcessGroup, ...]:
        ranks = tuple(dist.get_process_group_ranks(group))
        cache = getattr(self, "_decoder_pipeline_link_subgroups", None)
        if cache is None or ranks not in cache:
            raise RuntimeError("decoder pipeline link groups were not initialized")
        return cache[ranks]

    def configure_decoder_parallel(self) -> VideoDecoderBackend:
        """Build decoder PP before optimizer/checkpoint/wrapper construction."""

        backend = getattr(self, "_decoder_backend", None)
        if backend is None:
            backend = LocalTokenizerDecoderBackend(self.tokenizer)
            object.__setattr__(self, "_decoder_backend", backend)
        stages = self.config.decoder_pipeline_stages
        if stages == 1 or not isinstance(backend, LocalTokenizerDecoderBackend):
            return backend
        if not dist.is_initialized():
            raise RuntimeError(
                "decoder_pipeline_stages>1 requires initialized torch.distributed"
            )
        group = self._decoder_pipeline_group()
        p2p_link_groups = self._decoder_pipeline_link_groups(group)
        if dist.get_world_size(group) != stages:
            raise ValueError(
                "decoder context group size "
                f"{dist.get_world_size(group)} does not match "
                f"decoder_pipeline_stages={stages}"
            )
        input_shape = tuple(self.config.decoder_pipeline_input_shape)
        temporal_chunk_size = self.config.decoder_pipeline_temporal_chunk_size
        vae = getattr(getattr(self.tokenizer, "model", None), "model", None)
        if vae is None:
            raise TypeError(
                "configured decoder PP requires tokenizer.model.model to expose Wan VAE modules"
            )
        parameter = next(vae.parameters(), None)
        if parameter is None:
            raise TypeError("Wan VAE must expose parameters for dtype/device inference")
        latent_example = torch.zeros(
            input_shape,
            dtype=parameter.dtype,
            device=parameter.device,
        )
        scale = getattr(getattr(self.tokenizer, "model", None), "scale", None)
        input_transform = WanDecoderInputTransform(vae.conv2, scale)
        # A decoder pipeline spans ranks that own different FSDP shards and
        # therefore finish recomputation at different times.  All stages must
        # leave the custom autograd function together before any one of them
        # can enter its next FSDP hook.  A shard- or replicate-only barrier is
        # too narrow and can itself race another stage's FSDP collective.
        completion_group = group
        backend = build_wan_recompute_pipeline_backend(
            vae,
            latent_example,
            num_stages=stages,
            group=group,
            p2p_link_groups=p2p_link_groups,
            input_transform=input_transform,
            temporal_chunk_size=temporal_chunk_size,
            cuts=self.config.decoder_pipeline_cuts,
            completion_group=completion_group,
        )
        self.set_decoder_backend(backend)
        stage_parameter_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in backend.stage_module.parameters()
        )
        runtime = backend.runtime
        item_count = len(getattr(runtime, "items", ()))
        partition = getattr(backend.stage_module, "partition", None)
        stage_layers = getattr(partition, "logical_names", ())
        stage_cache_slots = getattr(partition, "cache_slots", 0)
        completion_group_ranks = (
            dist.get_process_group_ranks(completion_group)
            if completion_group is not None
            else "world"
        )
        log.info(
            "Decoder pipeline configured: "
            f"global_rank={dist.get_rank()}, group_ranks={dist.get_process_group_ranks(group)}, "
            f"stage={backend.group_rank}/{stages}, "
            f"stage_parameter_mib={stage_parameter_bytes / 2**20:.2f}, "
            f"stage_cache_slots={stage_cache_slots}, stage_layers={stage_layers}, "
            f"temporal_chunk_size={temporal_chunk_size}, "
            f"stream_items={item_count}, "
            f"completion_group_ranks={completion_group_ranks}",
            rank0_only=False,
        )
        return backend

    def _ensure_decoder_backend(self, latents: torch.Tensor) -> VideoDecoderBackend:
        backend = getattr(self, "_decoder_backend", None)
        if backend is None:
            backend = self.configure_decoder_parallel()
        if (
            self.config.decoder_pipeline_stages > 1
            and isinstance(backend, LocalTokenizerDecoderBackend)
        ):
            raise RuntimeError(
                "decoder pipeline was not configured before forward; "
                "call configure_decoder_parallel() before wrapping the model"
            )
        configured_shape = self.config.decoder_pipeline_input_shape
        if configured_shape is not None and tuple(latents.shape) != tuple(configured_shape):
            raise ValueError(
                f"decoder latents have shape {tuple(latents.shape)}, "
                f"expected configured shape {tuple(configured_shape)}"
            )
        return backend

    def _decode(self, latents: torch.Tensor, requires_grad: bool) -> torch.Tensor:
        backend = self._ensure_decoder_backend(latents)
        video = backend.decode(
            latents,
            requires_grad=requires_grad,
        )
        return (video / 2 + 0.5).clamp(0, 1)

    def set_decoder_backend(self, backend: VideoDecoderBackend) -> None:
        """Install a runtime module while keeping frozen VAE weights out of DCP."""

        if not isinstance(backend, VideoDecoderBackend):
            raise TypeError(
                "decoder backend must implement decode(latents, *, requires_grad=...)"
            )
        self._modules.pop("_decoder_runtime_module", None)
        if isinstance(backend, nn.Module):
            self.add_module("_decoder_runtime_module", backend)
            self._install_decoder_runtime_state_hooks()
        object.__setattr__(self, "_decoder_backend", backend)

    def _install_decoder_runtime_state_hooks(self) -> None:
        if getattr(self, "_decoder_runtime_state_hooks_installed", False):
            return

        def strip_runtime_state(module, state_dict, prefix, local_metadata):
            del module, local_metadata
            runtime_prefix = prefix + "_decoder_runtime_module."
            for key in [key for key in state_dict if key.startswith(runtime_prefix)]:
                state_dict.pop(key)

        def ignore_runtime_missing(module, incompatible_keys):
            del module
            incompatible_keys.missing_keys[:] = [
                key
                for key in incompatible_keys.missing_keys
                if not key.startswith("_decoder_runtime_module.")
            ]

        self.register_state_dict_post_hook(strip_runtime_state)
        self.register_load_state_dict_post_hook(ignore_runtime_missing)
        object.__setattr__(self, "_decoder_runtime_state_hooks_installed", True)

    def require_decoder_higher_order_latent_gradients(self) -> None:
        """Fail at setup time when an objective needs decoder double backward."""

        backend = getattr(self, "_decoder_backend", None)
        if backend is None or not backend.supports_higher_order_latent_gradients:
            raise ValueError(
                f"{type(backend).__name__ if backend is not None else 'decoder backend'} "
                "does not support higher-order latent gradients"
            )

    def _represent(
        self, latents: torch.Tensor, *, requires_grad: bool
    ) -> tuple[torch.Tensor, ...]:
        backend = self._ensure_decoder_backend(latents)
        if isinstance(backend, RecomputePipelineDecoderBackend):
            return backend.represent(
                latents,
                tuple(matcher.representor for matcher in self.representation_fields),
                requires_grad=requires_grad,
            )
        video = self._decode(latents, requires_grad)
        return tuple(
            matcher.representor.extract_tokens(
                video,
                requires_grad=requires_grad,
            )
            for matcher in self.representation_fields
        )

    def _project_teacher_context(self, text):
        """Project frozen teacher text once; video representors return None."""
        if not all(
            getattr(field.representor, "input_domain", "video") == "latent"
            for field in self.representation_fields
        ):
            return None
        project_text = getattr(self.net, "project_text", None)
        if callable(project_text):
            # Real, fake and reference features use the same frozen teacher.
            # Student rollout projections include LoRA and cannot be reused.
            with lora_disabled(self.net), torch.no_grad():
                return project_text(text)
        return None

    def _paired_feature_kwargs(self, latents):
        """Draw one CP-consistent noisy feature query for a real/fake pair."""
        representors = [field.representor for field in self.representation_fields]
        domains = {getattr(rep, "input_domain", "video") for rep in representors}
        if domains == {"video"}:
            return {}
        if domains != {"latent"}:
            raise ValueError("latent-DiT and video representors cannot be mixed")
        signatures = [rep.feature_input_signature for rep in representors]
        if len(set(signatures)) != 1:
            raise ValueError("Latent feature fields must share one noise-time policy")
        timestep = representors[0].sample_noise_timesteps(self.net, latents)
        return dict(timestep=timestep,
                    feature_noise=self._synchronized_randn_like(latents.float()))

    def _represent_latent(
        self,
        latent: torch.Tensor,
        text: torch.Tensor,
        *,
        requires_grad: bool,
        gather_context_parallel: bool = True,
        projected_context: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        feature_noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Return teacher tokens in field order, optionally gathered across CP."""
        representors = [field.representor for field in self.representation_fields]
        field_layers = [
            validate_latent_layers(getattr(representor, "layers", ()))
            for representor in representors
        ]
        if len({
            representor.feature_input_signature for representor in representors
        }) != 1:
            raise ValueError("Latent feature fields must share one noise-time policy")
        extract_layers = getattr(
            representors[0], "extract_latent_tokens_for_layers", None
        )
        if not callable(extract_layers):
            raise TypeError("Latent representors must support shared layer extraction")
        # Share one frozen Wan pass for independent single-layer fields.
        # The extractor owns timestep dtype, LoRA disabling and input gradients.
        features_by_layer = extract_layers(
            self.net, latent, text,
            layers=tuple(layers[0] for layers in field_layers),
            projected_context=projected_context,
            **({"timestep": timestep} if timestep is not None else {}),
            **({"feature_noise": feature_noise} if feature_noise is not None else {}),
            requires_grad=requires_grad,
            gather_context_parallel=gather_context_parallel,
        )
        # Preserve field order, including fields that tap the same layer.
        return tuple(features_by_layer[layers[0]] for layers in field_layers)

    def _normalize_cached_latents(self, latents: torch.Tensor) -> torch.Tensor:
        if self.config.input_latents_normalized:
            return latents
        mean = self.tokenizer.model.mean.to(latents).view(1, -1, 1, 1, 1)
        std = self.tokenizer.model.std.to(latents).view(1, -1, 1, 1, 1)
        return (latents - mean) / std


    def _representation_grids(self, clean):
        """Return field token grids, with spatial pooling applied to latent grids."""
        input_domains = {
            getattr(getattr(matcher, "representor", None), "input_domain", "video")
            for matcher in self.representation_fields
        }
        if len(input_domains) > 1:
            raise ValueError("TBSM cannot mix latent and video representors")
        if input_domains == {"latent"}:
            return tuple(
                pooled_token_grid(
                    matcher.representor.token_grid_shape(clean),
                    self.config.latent_feature_spatial_pool,
                )
                for matcher in self.representation_fields
            )
        pixel_frames = self.tokenizer.get_pixel_num_frames(clean.shape[2])
        video_metadata = clean.new_empty(clean.shape[0], 3, pixel_frames, 1, 1)
        return tuple(
            matcher.representor.token_grid_shape(video_metadata)
            for matcher in self.representation_fields
        )

    def _represent_conditioned(
        self, latents, text, *, requires_grad, projected_context=None, timestep=None,
        feature_noise=None,
    ):
        """Extract field features, retaining input gradients only when requested."""
        input_domains = {
            getattr(getattr(matcher, "representor", None), "input_domain", "video")
            for matcher in self.representation_fields
        }
        if len(input_domains) > 1:
            raise ValueError("TBSM cannot mix latent and video representors")
        if input_domains != {"latent"}:
            return self._represent(latents, requires_grad=requires_grad)

        # TBSM needs complete CP token sequences for pooling and bearing/MSE.
        field_tokens = self._represent_latent(
            latents, text, requires_grad=requires_grad,
            gather_context_parallel=True, projected_context=projected_context, timestep=timestep,
            feature_noise=feature_noise,
        )
        token_grids = tuple(
            matcher.representor.token_grid_shape(latents)
            for matcher in self.representation_fields
        )
        pooled_tokens, _ = pool_latent_features(
            field_tokens, token_grids, self.config.latent_feature_spatial_pool,
        )
        return pooled_tokens

    @torch.no_grad()
    def validation_step(
        self, data_batch: dict[str, Any], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Compare features using a deterministic one-step validation rollout."""
        real_latents, condition, uncondition, text_embeddings, _ = (
            self._prepare_conditioned_batch(data_batch)
        )

        initial_noise = self._validation_noise(real_latents, iteration)
        generated_latents, _ = self.backward_simulation(
            condition,
            uncondition,
            real_latents.size(),
            n_steps=1,
            with_grad=False,
            initial_noise=initial_noise,
            initial_noise_is_synchronized=True,
        )
        feature_kwargs = self._paired_feature_kwargs(real_latents)
        teacher_context = self._project_teacher_context(text_embeddings)
        real_features = self._represent_conditioned(
            real_latents, text_embeddings, requires_grad=False,
            projected_context=teacher_context, **feature_kwargs,
        )
        generated_features = self._represent_conditioned(
            generated_latents, text_embeddings, requires_grad=False,
            projected_context=teacher_context, **feature_kwargs,
        )

        metrics: dict[str, torch.Tensor] = {}
        representation_losses = []
        for index, (real_tokens, generated_tokens) in enumerate(
            zip(real_features, generated_features)
        ):
            representation_mse = torch.nn.functional.mse_loss(
                generated_tokens.float(), real_tokens.float()
            )
            representation_similarity = torch.nn.functional.cosine_similarity(
                generated_tokens.float().mean(1), real_tokens.float().mean(1), dim=-1
            ).mean()
            suffix = f"_{index}" if len(real_features) > 1 else ""
            metrics[f"validation_representation_mse{suffix}"] = representation_mse
            metrics[f"validation_similarity{suffix}"] = representation_similarity
            representation_losses.append(representation_mse)
        validation_loss = torch.stack(representation_losses).mean()
        return metrics, validation_loss

    @torch.inference_mode()
    def forward(
        self,
        noisy: torch.Tensor,
        timestep: torch.Tensor,
        condition: TextCondition,
    ) -> torch.Tensor:
        return self._predict_x0(noisy, timestep, condition)
