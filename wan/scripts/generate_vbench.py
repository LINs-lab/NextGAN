#!/usr/bin/env python3
"""Generate VBench prompts from a Wan DCP; default to F81 shared-noise NextGAN2.

Each invocation is one model-parallel worker group. Multiple independent
groups divide prompts with ``global_index % group_count == group_index``.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import pickle
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import parallel_state

from third_party.imaginaire.lazy_config import instantiate
from third_party.imaginaire.utils import distributed
from third_party.imaginaire.utils.io import save_image_or_video
from method.sampling.callbacks import _decode_sampling_latents
from method.conditioning import DataType
from method.configs.pretrained_paths import WAN_1P3B_DIFFUSERS
from scripts.preflight import (
    inference_metadata, prepare_checkpoint_inference, prepare_inference_parallel,
    prepare_inference_steps, verify_training_recipe,
)
from scripts.vbench_generation_manifest import prepare_manifest, complete_group


SOURCE_ROOT = Path(__file__).resolve().parents[1]
VBENCH_INFO = (
    SOURCE_ROOT / "evaluation/vbench_text2video/prompts.json"
)
WAN_DIFFUSERS = WAN_1P3B_DIFFUSERS


def _video_path(output_dir: Path, prompt: str, sample_index: int) -> Path:
    # Match upstream RCM/VBench standard mode exactly.
    stem = prompt.replace("/", "-").replace("\n", " ")
    return output_dir / f"{stem}-{sample_index}.mp4"


def _prompt(row: dict) -> str:
    return row.get("prompt", row.get("prompt_en"))


def _generation_prompt(row: dict) -> str:
    return row.get("augmented_prompt", row.get("aug_prompt_en", _prompt(row)))


def _dimensions(row: dict) -> list[str]:
    return row.get("dimensions", row.get("dimension", []))


def _load_rows(
    prompt_file: Path, dimensions: str, limit: int | None
) -> list[dict]:
    entries = json.loads(prompt_file.read_text(encoding="utf-8"))
    available = sorted({dim for entry in entries for dim in _dimensions(entry)})
    wanted = set(available if dimensions == "all" else dimensions.split(","))
    unknown = wanted - set(available)
    if unknown:
        raise ValueError(f"unknown VBench dimensions: {sorted(unknown)}")
    rows = [entry for entry in entries if wanted.intersection(_dimensions(entry))]
    return rows if limit is None else rows[:limit]


def _initialize_parallel(context_parallel_size: int) -> None:
    distributed.init()
    kwargs = {
        "pipeline_model_parallel_size": 1,
        "tensor_model_parallel_size": 1,
        "context_parallel_size": context_parallel_size,
    }
    if "create_gloo_process_groups" in inspect.signature(
        parallel_state.initialize_model_parallel
    ).parameters:
        kwargs["create_gloo_process_groups"] = False
    parallel_state.initialize_model_parallel(**kwargs)


def _load_text_encoder(model_dir: Path, device: torch.device):
    from transformers import AutoTokenizer, UMT5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir / "tokenizer", local_files_only=True
    )
    encoder = UMT5EncoderModel.from_pretrained(
        model_dir / "text_encoder",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).eval()
    encoder = encoder.to(device)
    return tokenizer, encoder


@torch.inference_mode()
def _encode_prompt(
    prompt: str,
    tokenizer,
    encoder,
    device: torch.device,
) -> torch.Tensor:
    tokens = tokenizer(
        prompt,
        add_special_tokens=True,
        padding="max_length",
        truncation=True,
        max_length=512,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids = tokens.input_ids.to(device)
    attention_mask = tokens.attention_mask.to(device)
    embedding = encoder(
        input_ids=input_ids, attention_mask=attention_mask
    ).last_hidden_state
    embedding = embedding * attention_mask.unsqueeze(-1).to(embedding.dtype)
    return embedding.contiguous()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--strict-checkpoint", action="store_true",
                        help="Strict full-model loading; always enabled for latent-DiT recipes.")
    parser.add_argument(
        "--retain-matchers", action="store_true",
        help="Keep representation fields for other methods; retained NextGAN2 always keeps them.",
    )
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument(
        "--sigma-max",
        type=float,
        help="Override the checkpoint config's rCM maximum noise level.",
    )
    parser.add_argument(
        "--unconditional-embedding-path",
        type=Path,
        help="Path to the unconditional UMT5 embedding when guidance scale is not 1",
    )
    parser.add_argument("--context-parallel-size", type=int, default=4)
    parser.add_argument("--fsdp-shard-size", type=int, default=4)
    parser.add_argument("--group-index", type=int, required=True)
    parser.add_argument("--group-count", type=int, required=True)
    parser.add_argument("--dimensions", default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--text-model", type=Path, default=WAN_DIFFUSERS)
    parser.add_argument(
        "--prompt-file", type=Path, default=VBENCH_INFO,
        help="VBench metadata JSON; use VBench_aug_full_info.json for augmented generation prompts.",
    )
    parser.add_argument(
        "--config-module", default="method.configs.experiments.nextgan2.wan21_1p3b",
        help="Python module exposing make_config() for the checkpoint recipe.",
    )
    parser.add_argument(
        "--config-file",
        type=Path,
        help="Trusted training config.pkl. Takes precedence over --config-module.",
    )
    return parser.parse_args()


def prepare_config(args):
    if args.config_file is not None:
        with args.config_file.open("rb") as handle:
            config = pickle.load(handle)
        config_source = str(args.config_file.resolve())
    else:
        import importlib

        config = importlib.import_module(args.config_module).make_config()
        config_source = args.config_module
    # Training freezes attrs-based configs before persisting them. Only the
    # checkpoint subsection needs mutation for inference-time loading.
    if getattr(config.checkpoint, "_is_frozen", False):
        config.checkpoint._is_frozen = False
    state_shape = (1, 16, (args.num_frames - 1) // 4 + 1, 60, 104)
    prepare_inference_parallel(
        config, context_parallel_size=args.context_parallel_size,
        fsdp_shard_size=args.fsdp_shard_size, state_shape=state_shape,
    )
    config.model.config.guidance_scale = args.guidance_scale
    if args.sigma_max is not None:
        config.model.config.rcm_sigma_max = args.sigma_max
    if args.unconditional_embedding_path is not None:
        config.model.config.unconditional_embedding_path = str(
            args.unconditional_embedding_path
        )
    if args.guidance_scale != 1.0 and not config.model.config.unconditional_embedding_path:
        raise ValueError(
            "guidance scale is not 1, but no unconditional embedding was configured; "
            "pass --unconditional-embedding-path"
        )
    prepare_inference_steps(config, args.steps)
    prepare_checkpoint_inference(config, args.checkpoint, num_frames=args.num_frames,
                                 strict=args.strict_checkpoint, retain_matchers=args.retain_matchers)
    return config, config_source


def main() -> None:
    args = parse_args()
    if args.steps < 1:
        raise ValueError(f"steps must be positive, got {args.steps}")
    if args.num_samples < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("num-samples and limit must be positive")
    if args.num_frames < 1 or (args.num_frames - 1) % 4:
        raise ValueError("num-frames must be 1 modulo 4 for the Wan VAE")
    if args.sigma_max is not None and args.sigma_max <= 0:
        raise ValueError(f"sigma-max must be positive, got {args.sigma_max}")
    if args.context_parallel_size < 1 or args.fsdp_shard_size < 1:
        raise ValueError("parallel sizes must be positive")
    if not 0 <= args.group_index < args.group_count:
        raise ValueError(
            f"invalid group index/count: {args.group_index}/{args.group_count}"
        )
    config, config_source = prepare_config(args)
    verify_training_recipe(config, world_size=int(os.environ.get("WORLD_SIZE", "1")))
    _initialize_parallel(args.context_parallel_size)
    rank = dist.get_rank()
    local_device = torch.device("cuda", torch.cuda.current_device())

    model = instantiate(config.model).eval()
    model.on_train_start()
    checkpointer = instantiate(
        config.checkpoint.type, config.checkpoint, config.job, callbacks=None
    )
    checkpointer.load(model)
    state_shape = (1, 16, (args.num_frames - 1) // 4 + 1, 60, 104)

    tokenizer = encoder = None
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        tokenizer, encoder = _load_text_encoder(args.text_model, local_device)

    rows = _load_rows(args.prompt_file, args.dimensions, args.limit)
    assigned = [
        (index, row)
        for index, row in enumerate(rows)
        if index % args.group_count == args.group_index
    ]
    if rank == 0:
        print(
            f"[group {args.group_index}/{args.group_count}] "
            f"assigned {len(assigned)}/{len(rows)} prompts",
            flush=True,
        )

        manifest = {
            **inference_metadata(config, model),
            "checkpoint": str(args.checkpoint.resolve()),
            "config": config_source,
            "sampler": "wan_backward_simulation",
            "nfe": args.steps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
            "seed_rule": "base_seed + global_prompt_index * num_samples + sample_index",
            "height": 480,
            "width": 832,
            "num_frames": args.num_frames,
            "fps": args.fps,
            "num_samples": args.num_samples,
            "dimensions": args.dimensions,
            "group_count": args.group_count,
            "videos": [
                {
                    "prompt": _prompt(row),
                    "generation_prompt": _generation_prompt(row),
                    "dimensions": _dimensions(row),
                    "paths": [str(_video_path(args.output_dir, _prompt(row), i)) for i in range(args.num_samples)],
                }
                for index, row in enumerate(rows)
            ],
            "prompt_file": str(args.prompt_file.resolve()),
            "prompt_key": "augmented_prompt" if any("augmented_prompt" in r for r in rows) else "prompt_en",
            "status": "planned",
        }
        prepare_manifest(args.output_dir, manifest)

    completed = 0
    for index, row in assigned:
        prompt = _generation_prompt(row)
        outputs = [_video_path(args.output_dir, _prompt(row), i) for i in range(args.num_samples)]
        exists = all(output.is_file() and output.stat().st_size > 0 for output in outputs) if rank == 0 else False
        exists_tensor = torch.tensor(int(exists), device=local_device)
        dist.broadcast(exists_tensor, src=0)
        if exists_tensor.item():
            completed += 1
            continue

        if rank == 0:
            embedding = _encode_prompt(
                prompt, tokenizer, encoder, local_device
            )
        else:
            embedding = torch.empty(
                (1, 512, 4096), device=local_device, dtype=torch.bfloat16
            )
        dist.broadcast(embedding, src=0)

        batch = {"t5_text_embeddings": embedding}
        condition, uncondition = model._get_condition_uncondition(batch)
        condition = condition.edit_data_type(DataType.VIDEO)
        uncondition = uncondition.edit_data_type(DataType.VIDEO)
        shape_ref = torch.empty(state_shape, **model.tensor_kwargs)
        shape_ref, condition, uncondition = model.sync(
            shape_ref, condition, uncondition
        )

        with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for sample_index, output in enumerate(outputs):
                output_exists = output.is_file() and output.stat().st_size > 0 if rank == 0 else False
                output_exists_tensor = torch.tensor(int(output_exists), device=local_device)
                dist.broadcast(output_exists_tensor, src=0)
                if output_exists_tensor.item():
                    continue
                torch.cuda.manual_seed(args.seed + index * args.num_samples + sample_index)
                initial_noise = torch.randn_like(shape_ref)
                latents = model.backward_simulation(
                    condition, uncondition, shape_ref.shape, n_steps=args.steps,
                    with_grad=False, initial_noise=initial_noise,
                    initial_noise_is_synchronized=True,
                )[0]
                video = _decode_sampling_latents(model, latents)
                if video is not None:
                    save_image_or_video(video, str(output), fps=args.fps)
                    print(f"[group {args.group_index}] saved {output.name}", flush=True)
                    del video
                del initial_noise, latents
                torch.cuda.empty_cache()
            completed += 1

        del embedding, batch, condition, uncondition, shape_ref
        gc.collect()
        torch.cuda.empty_cache()

    dist.barrier()
    if rank == 0:
        complete_group(args.output_dir, manifest, args.group_index, len(assigned))

    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
