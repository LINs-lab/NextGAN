#!/usr/bin/env python3
"""Sample the base Wan DCP with Flow-Match Euler, without LoRA weights."""

from __future__ import annotations

import argparse
import inspect
import io
import json
import math
import os
import tarfile
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from megatron.core import parallel_state

from third_party.imaginaire.lazy_config import instantiate
from third_party.imaginaire.utils import distributed
from third_party.imaginaire.utils.io import save_image_or_video
from method.sampling.callbacks import _comparison_grid
from method.conditioning import DataType, TextCondition
from method.configs.builders.tbsm import make_config
from method.sampling.euler import FlowEulerSampler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[50])
    parser.add_argument("--seed", type=int, default=17_000)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument(
        "--flow-shift",
        type=float,
        default=3.0,
        help="Euler flow shift (default: 3, matching FlowEulerSampler).",
    )
    return parser.parse_args()


def load_first_sample(path: Path) -> dict[str, object]:
    with tarfile.open(path, "r") as archive:
        latent_name = next(
            name for name in archive.getnames() if name.endswith(".latent.pt")
        )
        prefix = latent_name[: -len("latent.pt")]
        members = {
            key: archive.extractfile(f"{prefix}{suffix}")
            for key, suffix in {
                "latent": "latent.pt",
                "embedding": "embed.pt",
                "prompt": "prompt.txt",
            }.items()
        }
        if any(stream is None for stream in members.values()):
            raise RuntimeError(f"Incomplete sample {prefix!r} in {path}")
        latent = torch.load(
            io.BytesIO(members["latent"].read()),
            map_location="cpu",
            weights_only=True,
        )
        embedding = torch.load(
            io.BytesIO(members["embedding"].read()),
            map_location="cpu",
            weights_only=True,
        )
        prompt = members["prompt"].read().decode("utf-8").strip()
    return {
        "latents": latent.unsqueeze(0),
        "t5_text_embeddings": embedding.unsqueeze(0),
        "prompt": prompt,
        "sample_key": prefix.rstrip("."),
    }


def euler_flow_match(
    model: Any,
    condition: TextCondition,
    uncondition: TextCondition,
    *,
    num_steps: int,
    initial_noise: torch.Tensor,
    guidance_scale: float,
    flow_shift: float,
) -> torch.Tensor:
    sampler = FlowEulerSampler(num_train_timesteps=1000, sigma_max=1.0, sigma_min=0.0)
    sampler.set_timesteps(
        num_inference_steps=num_steps,
        device=initial_noise.device,
        shift=flow_shift,
    )
    x = model.sync(initial_noise.to(dtype=torch.float64))
    ones = torch.ones(x.size(0), device=x.device, dtype=torch.float32)
    for t in sampler.timesteps:
        timestep = model.sync(t.to(dtype=torch.float32) * ones)
        velocity = model._predict_velocity(x, timestep, condition).float()
        if guidance_scale != 1.0:
            velocity_uncond = model._predict_velocity(x, timestep, uncondition).float()
            velocity = velocity_uncond + guidance_scale * (velocity - velocity_uncond)
        x = sampler.step(velocity, t, x)
    return x.float()


def initialize_parallel(context_parallel_size: int) -> None:
    distributed.init()
    kwargs = {
        "pipeline_model_parallel_size": 1,
        "tensor_model_parallel_size": 1,
        "context_parallel_size": context_parallel_size,
    }
    if (
        "create_gloo_process_groups"
        in inspect.signature(parallel_state.initialize_model_parallel).parameters
    ):
        kwargs["create_gloo_process_groups"] = False
    parallel_state.initialize_model_parallel(**kwargs)


def main() -> None:
    args = parse_args()
    steps = tuple(args.steps)
    if not steps or any(step < 1 for step in steps):
        raise ValueError(f"steps must contain positive integers, got {steps}")
    if len(set(steps)) != len(steps):
        raise ValueError(f"steps must be unique, got {steps}")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (1, 2, 3, 4, 6, 12):
        raise ValueError(
            f"WORLD_SIZE must divide Wan's 12 attention heads; got {world_size}"
        )
    config = make_config()
    config.model_parallel.context_parallel_size = world_size
    config.model.config.fsdp_shard_size = world_size
    config.model.config.lora.enabled = False
    config.model.config.matchers = []
    config.model.config.guidance_scale = 1.0
    flow_shift = args.flow_shift
    if not math.isfinite(flow_shift) or flow_shift <= 0:
        raise ValueError("flow-shift must be finite and positive")
    initialize_parallel(world_size)

    model = instantiate(config.model).eval()
    model.on_train_start()
    sample = load_first_sample(args.tar)
    latents = sample["latents"].to(**model.tensor_kwargs)
    embedding = sample["t5_text_embeddings"].to(**model.tensor_kwargs)
    batch = {"t5_text_embeddings": embedding}
    condition, uncondition = model._get_condition_uncondition(batch)
    condition = condition.edit_data_type(DataType.VIDEO)
    uncondition = uncondition.edit_data_type(DataType.VIDEO)
    latents, condition, uncondition = model.sync(latents, condition, uncondition)

    cuda_device = torch.cuda.current_device()
    with torch.inference_mode(), torch.random.fork_rng(devices=[cuda_device]):
        torch.cuda.manual_seed(args.seed)
        initial_noise = torch.randn_like(latents)
        generated = {
            step: euler_flow_match(
                model,
                condition,
                uncondition,
                num_steps=step,
                initial_noise=initial_noise,
                guidance_scale=config.model.config.guidance_scale,
                flow_shift=flow_shift,
            )
            for step in steps
        }

        if distributed.is_rank0():
            args.output_dir.mkdir(parents=True, exist_ok=True)
            decoded = {}
            for step, value in generated.items():
                video = model.tokenizer.decode(value)
                decoded[step] = (video.float().cpu() / 2 + 0.5).clamp(0, 1)
                save_image_or_video(
                    decoded[step],
                    str(args.output_dir / f"base_wan_step{step}.mp4"),
                    fps=args.fps,
                )
                del video

            real = model.tokenizer.decode(latents)
            real = (real.float().cpu() / 2 + 0.5).clamp(0, 1)
            save_image_or_video(
                real,
                str(args.output_dir / "real_reference.mp4"),
                fps=args.fps,
            )
            grid = _comparison_grid([real, *(decoded[step] for step in steps)])
            step_suffix = "_".join(f"step{step}" for step in steps)
            save_image_or_video(
                grid,
                str(args.output_dir / f"base_wan_real_{step_suffix}.mp4"),
                fps=args.fps,
            )
            metadata = {
                "checkpoint": config.model.config.pretrained_dcp,
                "lora_enabled": False,
                "sampler": "flow_match_euler",
                "guidance_scale": config.model.config.guidance_scale,
                "flow_shift": flow_shift,
                "steps": list(steps),
                "seed": args.seed,
                "fps": args.fps,
                "prompt": sample["prompt"],
                "sample_key": sample["sample_key"],
                "source_tar": str(args.tar),
                "layout": ["real", *[f"step_{step}" for step in steps]],
            }
            with (args.output_dir / "metadata.json").open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(metadata, file, ensure_ascii=False, indent=2)

    dist.barrier()
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
