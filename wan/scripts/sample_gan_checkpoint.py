#!/usr/bin/env python3
"""Sample a GAN Wan checkpoint with a supplied text prompt."""

from __future__ import annotations

from method.configs.pretrained_paths import WAN_1P3B_DIFFUSERS

import argparse
import importlib
import inspect
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import parallel_state

from third_party.imaginaire.lazy_config import instantiate
from third_party.imaginaire.utils import distributed
from third_party.imaginaire.utils.io import save_image_or_video
from method.sampling.callbacks import _comparison_grid, _decode_sampling_latents
from method.conditioning import DataType
from scripts.preflight import (
    inference_metadata, prepare_checkpoint_inference, prepare_inference_parallel,
    prepare_inference_steps, verify_training_recipe,
)


DEFAULT_TEXT_MODEL = WAN_1P3B_DIFFUSERS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    prompt_group = p.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt")
    prompt_group.add_argument("--prompt-file", type=Path)
    prompt_group.add_argument("--prompt-json", type=Path)
    p.add_argument("--prompt-index", type=int)
    p.add_argument(
        "--config-module",
        default="method.configs.experiments.logistic.wan21_1p3b_internvideo_next_dinov3",
        help="Python module exposing make_config() for the checkpoint recipe",
    )
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--seed", type=int, default=17000)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--num-frames", type=int, default=81)
    p.add_argument("--context-parallel-size", type=int, default=4)
    p.add_argument("--fsdp-shard-size", type=int, default=8)
    p.add_argument("--text-model", type=Path, default=DEFAULT_TEXT_MODEL)
    return p.parse_args()


def initialize_parallel(context_parallel_size: int) -> None:
    distributed.init()
    kwargs = dict(pipeline_model_parallel_size=1, tensor_model_parallel_size=1,
                  context_parallel_size=context_parallel_size)
    if "create_gloo_process_groups" in inspect.signature(parallel_state.initialize_model_parallel).parameters:
        kwargs["create_gloo_process_groups"] = False
    parallel_state.initialize_model_parallel(**kwargs)


@torch.inference_mode()
def encode_prompt_cpu(prompt: str, model_dir: Path) -> torch.Tensor:
    from transformers import AutoTokenizer, UMT5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
    encoder = UMT5EncoderModel.from_pretrained(model_dir / "text_encoder", torch_dtype=torch.bfloat16).eval()
    tokens = tokenizer(prompt, add_special_tokens=True, padding="max_length", truncation=True,
                       max_length=512, return_attention_mask=True, return_tensors="pt")
    embedding = encoder(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask).last_hidden_state
    embedding = embedding * tokens.attention_mask.unsqueeze(-1).to(embedding.dtype)
    return embedding.to(dtype=torch.bfloat16).contiguous()


def prepare_config(args, steps):
    config = importlib.import_module(args.config_module).make_config()
    state_shape = (1, 16, (args.num_frames - 1) // 4 + 1, 60, 104)
    prepare_inference_parallel(
        config, context_parallel_size=args.context_parallel_size,
        fsdp_shard_size=args.fsdp_shard_size, state_shape=state_shape,
    )
    prepare_inference_steps(config, max(steps))
    prepare_checkpoint_inference(config, args.checkpoint, num_frames=args.num_frames)
    return config


def main() -> None:
    args = parse_args()
    prompt = args.prompt
    if args.prompt_file is not None:
        prompt_text = args.prompt_file.read_text(encoding="utf-8")
        prompts = [line[1:-1] for line in prompt_text.splitlines()
                   if len(line) >= 2 and line.startswith("`") and line.endswith("`")]
        if len(prompts) != 1:
            raise ValueError(
                f"Expected exactly one backtick-delimited prompt in {args.prompt_file}, got {len(prompts)}"
            )
        prompt = prompts[0]
    if args.prompt_json is not None:
        if args.prompt_index is None:
            raise ValueError("--prompt-index is required with --prompt-json")
        prompt_records = json.loads(args.prompt_json.read_text(encoding="utf-8"))
        if not 0 <= args.prompt_index < len(prompt_records):
            raise IndexError(
                f"prompt-index {args.prompt_index} is outside [0, {len(prompt_records)})"
            )
        prompt = prompt_records[args.prompt_index]["aug_prompt_en"]
    if args.num_frames < 1 or (args.num_frames - 1) % 4:
        raise ValueError("num-frames must be 1 modulo 4 for the Wan VAE")
    steps = tuple(dict.fromkeys(int(s) for s in args.steps))
    if not steps or any(s < 1 or s > 4 for s in steps):
        raise ValueError(f"steps must be in 1..4, got {steps}")
    if args.context_parallel_size < 1 or args.fsdp_shard_size < 1:
        raise ValueError("parallel sizes must be positive")
    # Wan VAE uses a temporal compression ratio of four after the first frame.
    latent_frames = (args.num_frames - 1) // 4 + 1
    state_shape = (1, 16, latent_frames, 60, 104)
    config = prepare_config(args, steps)
    verify_training_recipe(config, world_size=int(os.environ.get("WORLD_SIZE", "1")))
    initialize_parallel(args.context_parallel_size)
    rank = dist.get_rank()

    model = instantiate(config.model).eval()
    model.on_train_start()
    checkpointer = instantiate(config.checkpoint.type, config.checkpoint, config.job, callbacks=None)
    checkpointer.load(model)

    if rank == 0:
        embedding = encode_prompt_cpu(prompt, args.text_model)
    else:
        embedding = torch.empty((1, 512, 4096), dtype=torch.bfloat16)
    embedding = embedding.cuda()
    dist.broadcast(embedding, src=0)
    batch = {"t5_text_embeddings": embedding}
    condition, uncondition = model._get_condition_uncondition(batch)
    condition = condition.edit_data_type(DataType.VIDEO)
    uncondition = uncondition.edit_data_type(DataType.VIDEO)

    shape_ref = torch.empty(state_shape, **model.tensor_kwargs)
    shape_ref, condition, uncondition = model.sync(shape_ref, condition, uncondition)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(args.seed)
        initial_noise = torch.randn_like(shape_ref)
        generated = {step: model.backward_simulation(condition, uncondition, shape_ref.shape,
                                                      n_steps=step, with_grad=False,
                                                      initial_noise=initial_noise,
                                                      initial_noise_is_synchronized=True)[0]
                     for step in steps}

    # Decoder-pipeline backends are collective: every rank must enter each
    # decode, while only rank 0 owns the output files. The helper also keeps
    # the single-stage tokenizer path and pipeline path on the same [0, 1]
    # video-value contract.
    decoded = []
    for step in steps:
        video = _decode_sampling_latents(model, generated[step])
        if video is not None:
            decoded.append(video)

    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for step, video in zip(steps, decoded, strict=True):
            save_image_or_video(
                video,
                str(args.output_dir / f"step{step}.mp4"),
                fps=args.fps,
            )
        grid = _comparison_grid(decoded)
        save_image_or_video(
            grid,
            str(
                args.output_dir
                / ("comparison_" + "_".join(f"step{s}" for s in steps) + ".mp4")
            ),
            fps=args.fps,
        )
        metadata = {
            **inference_metadata(config, model),
            "checkpoint": str(args.checkpoint),
            "prompt": prompt,
            "seed": args.seed,
            "config_module": args.config_module,
            "steps": list(steps),
            "fps": args.fps,
            "num_frames": args.num_frames,
            "resolution": [832, 480],
            "latent_shape": list(state_shape),
        }
        (args.output_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(metadata, ensure_ascii=False))
    dist.barrier()
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
