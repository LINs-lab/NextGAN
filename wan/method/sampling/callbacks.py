"""Periodic qualitative sampling for Wan representation methods."""

from __future__ import annotations

from method.configs.pretrained_paths import WAN_1P3B_DIFFUSERS

import json
import os
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

import torch

from third_party.imaginaire.callbacks.every_n import EveryN
from third_party.imaginaire.model import ImaginaireModel
from third_party.imaginaire.utils import distributed, log
from third_party.imaginaire.utils.io import save_image_or_video
from method.conditioning import DataType

if TYPE_CHECKING:
    from method.training.trainer import VideoTrainer


def _cache_sampling_batch(data_batch: dict[str, Any]) -> dict[str, Any]:
    """Keep one fixed sample without retaining the training graph or GPU memory."""
    cached: dict[str, Any] = {}
    for key in ("latents", "t5_text_embeddings", "text_attention_mask"):
        value = data_batch.get(key)
        if isinstance(value, torch.Tensor):
            cached[key] = value[:1].detach().cpu().clone()

    prompts = data_batch.get("prompts")
    if isinstance(prompts, (list, tuple)) and prompts:
        cached["prompts"] = [str(prompts[0])]
    elif isinstance(prompts, str):
        cached["prompts"] = [prompts]

    required = {"latents", "t5_text_embeddings"}
    missing = sorted(required - cached.keys())
    if missing:
        raise KeyError(f"Video sampling batch is missing required keys: {missing}")
    return cached


def _encode_fixed_prompt(prompt: str) -> torch.Tensor:
    """Encode a fixed prompt with the local Wan UMT5 encoder on rank 0."""
    from transformers import AutoTokenizer, UMT5EncoderModel

    model_dir = os.environ.get(
        "RCM_WAN_TEXT_ENCODER_DIR",
        str(WAN_1P3B_DIFFUSERS),
    )
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
    encoder = UMT5EncoderModel.from_pretrained(
        os.path.join(model_dir, "text_encoder"), torch_dtype=torch.bfloat16
    ).eval()
    tokens = tokenizer(
        [prompt], add_special_tokens=True, padding="max_length", truncation=True,
        max_length=512, return_attention_mask=True, return_tensors="pt",
    )
    with torch.inference_mode():
        embedding = encoder(
            input_ids=tokens.input_ids, attention_mask=tokens.attention_mask
        ).last_hidden_state
    embedding = embedding * tokens.attention_mask.unsqueeze(-1).to(embedding.dtype)
    del encoder, tokenizer
    return embedding.to(dtype=torch.bfloat16).contiguous()


def _comparison_grid(videos: Sequence[torch.Tensor]) -> torch.Tensor:
    """Arrange B=1 videos horizontally as a single C,T,H,W video."""
    if not videos:
        raise ValueError("At least one video is required")
    shapes = [tuple(video.shape) for video in videos]
    if any(video.ndim != 5 or video.shape[0] != 1 for video in videos):
        raise ValueError(f"Expected B=1 videos in B,C,T,H,W layout, got {shapes}")
    if any(video.shape[1:4] != videos[0].shape[1:4] for video in videos[1:]):
        raise ValueError(f"Video channel/frame/height dimensions must match, got {shapes}")
    return torch.cat(tuple(videos), dim=-1).squeeze(0)


def _decode_sampling_latents(
    model: ImaginaireModel, latents: torch.Tensor
) -> torch.Tensor | None:
    """Decode one sample without violating decoder-pipeline collectives."""

    pipeline_stages = int(getattr(model.config, "decoder_pipeline_stages", 1))
    if pipeline_stages > 1:
        decode = getattr(model, "_decode", None)
        if not callable(decode):
            raise TypeError(
                "decoder-pipeline sampling requires model._decode(latents, requires_grad)"
            )
        # The pipeline backend is collective: every stage rank must enter the
        # decode even though only global rank 0 writes the qualitative sample.
        video = decode(latents, requires_grad=False)
        return video.float().cpu() if distributed.get_rank() == 0 else None

    if distributed.get_rank() != 0:
        return None
    video = model.tokenizer.decode(latents)
    return (video.float().cpu() / 2 + 0.5).clamp(0, 1)


class VideoSampleCallback(EveryN):
    """Generate a fixed real/1-step/2-step/4-step comparison during training."""

    def __init__(
        self,
        every_n: int,
        sample_steps: Sequence[int] = (1, 2, 4),
        seed: int = 17000,
        fps: int = 16,
        output_subdir: str = "video_samples",
        fixed_prompt: str | None = None,
        run_at_start: bool = False,
        run_on_resume: bool = False,
        step_offset: int = 0,
    ) -> None:
        super().__init__(
            every_n=every_n,
            run_at_start=run_at_start,
            step_offset=step_offset,
        )
        steps = tuple(int(step) for step in sample_steps)
        if not steps or any(step < 1 for step in steps):
            raise ValueError(f"sample_steps must contain positive integers, got {steps}")
        if len(set(steps)) != len(steps):
            raise ValueError(f"sample_steps must be unique, got {steps}")
        self.sample_steps = steps
        self.seed = int(seed)
        self.fps = int(fps)
        self.output_subdir = output_subdir
        self.fixed_prompt = fixed_prompt
        self.run_on_resume = bool(run_on_resume)
        self._fixed_batch: dict[str, Any] | None = None
        self._is_first_training_step = True

    def on_train_start(self, model: ImaginaireModel, iteration: int = 0) -> None:
        del model, iteration
        self.output_dir = os.path.join(self.config.job.path_local, self.output_subdir)
        if distributed.get_rank() == 0:
            os.makedirs(self.output_dir, exist_ok=True)
            log.info(f"Video qualitative samples will be saved to {self.output_dir}")

    def on_training_step_end(
        self,
        model: ImaginaireModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self._fixed_batch is None:
            self._fixed_batch = _cache_sampling_batch(data_batch)
            if self.fixed_prompt is not None:
                # Rank 0 performs the expensive CPU encode, then all ranks use
                # the identical embedding for the collective sampling pass.
                if distributed.get_rank() == 0:
                    fixed_embedding = _encode_fixed_prompt(self.fixed_prompt)
                else:
                    fixed_embedding = torch.empty(
                        (1, 512, self._fixed_batch["t5_text_embeddings"].shape[-1]),
                        dtype=torch.bfloat16,
                    )
                fixed_embedding = fixed_embedding.cuda()
                torch.distributed.broadcast(fixed_embedding, src=0)
                self._fixed_batch["t5_text_embeddings"] = fixed_embedding.cpu()
                self._fixed_batch["prompts"] = [self.fixed_prompt]
        run_on_this_step = self.run_on_resume and self._is_first_training_step and iteration > 1
        self._is_first_training_step = False
        if run_on_this_step:
            self.every_n_impl(self.trainer, model, data_batch, output_batch, loss, iteration)
            if self.barrier_after_run:
                distributed.barrier()
            return
        super().on_training_step_end(
            model, data_batch, output_batch, loss, iteration
        )

    @torch.inference_mode()
    def every_n_impl(
        self,
        trainer: VideoTrainer,
        model: ImaginaireModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int,
    ) -> None:
        del trainer, data_batch, output_batch, loss
        if self._fixed_batch is None:
            raise RuntimeError("Fixed sampling batch was not initialized")
        # Sampling chooses its own inference step counts. The training rollout
        # cap controls gradient-bearing simulations, not this no-grad path.

        module_modes = [(module, module.training) for module in model.modules()]
        model.eval()
        try:
            cached = {
                key: value.to(device="cuda") if isinstance(value, torch.Tensor) else value
                for key, value in self._fixed_batch.items()
            }
            clean = model._normalize_cached_latents(
                cached["latents"].to(**model.tensor_kwargs)
            )
            cached["t5_text_embeddings"] = cached["t5_text_embeddings"].to(
                **model.tensor_kwargs
            )
            condition, uncondition = model._get_condition_uncondition(cached)
            condition = condition.edit_data_type(DataType.VIDEO)
            uncondition = uncondition.edit_data_type(DataType.VIDEO)
            clean, condition, uncondition = model.sync(clean, condition, uncondition)

            cuda_device = torch.cuda.current_device()
            with torch.random.fork_rng(devices=[cuda_device]):
                torch.cuda.manual_seed(self.seed)
                initial_noise = torch.randn_like(clean)
                generated = [
                    model.backward_simulation(
                        condition,
                        uncondition,
                        clean.size(),
                        n_steps=step,
                        with_grad=False,
                        initial_noise=initial_noise,
                        initial_noise_is_synchronized=True,
                    )[0]
                    for step in self.sample_steps
                ]

            videos = []
            for latents in (clean, *generated):
                video = _decode_sampling_latents(model, latents)
                if video is not None:
                    videos.append(video)

            if distributed.get_rank() == 0:
                grid = _comparison_grid(videos)
                base_name = f"iter_{iteration:09d}_real_" + "_".join(
                    f"step{step}" for step in self.sample_steps
                )
                save_image_or_video(
                    grid,
                    os.path.join(self.output_dir, base_name),
                    fps=self.fps,
                )
                metadata = {
                    "iteration": iteration,
                    "seed": self.seed,
                    "sample_steps": list(self.sample_steps),
                    "layout": ["real", *[f"step_{step}" for step in self.sample_steps]],
                    "prompt": (self._fixed_batch.get("prompts") or [None])[0],
                }
                if hasattr(model, "generator_ema"):
                    metadata.update(weight_selection="ema", generator_ema_updates=model.generator_ema.updates.item())
                with open(
                    os.path.join(self.output_dir, f"{base_name}.json"),
                    "w",
                    encoding="utf-8",
                ) as file:
                    json.dump(metadata, file, ensure_ascii=False, indent=2)
                log.info(f"Saved video qualitative sample at iteration {iteration}")
        finally:
            for module, training in module_modes:
                module.training = training
            torch.cuda.empty_cache()


class EarlyVideoSampleCallback(VideoSampleCallback):
    """Sample at selected early iterations in addition to the regular interval."""

    def __init__(self, *, early_iterations=(10, 50), **kwargs):
        super().__init__(**kwargs)
        self.early_iterations = tuple(early_iterations)

    def on_training_step_end(self, model, data_batch, output_batch, loss, iteration=0):
        super().on_training_step_end(model, data_batch, output_batch, loss, iteration)
        if iteration in self.early_iterations and iteration % self.every_n:
            self.every_n_impl(
                self.trainer, model, data_batch, output_batch, loss, iteration
            )
            torch.distributed.barrier()
