#!/usr/bin/env python3
"""Generate the shared 944-prompt VBench suite with AnyFlow or official rCM."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("anyflow", "rcm"), required=True)
    parser.add_argument("--model-size", choices=("1.3B", "14B"), default="1.3B")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sigma-max", type=float, default=80.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--vae-path", type=Path)
    parser.add_argument("--text-model", type=Path)
    return parser.parse_args()


def video_path(output_dir: Path, prompt: str, sample_index: int) -> Path:
    stem = prompt.replace("/", "-").replace("\n", " ")
    return output_dir / f"{stem}-{sample_index}.mp4"


def load_rows(path: Path, limit: int | None) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return rows if limit is None else rows[:limit]


def write_manifest(args: argparse.Namespace, rows: list[dict]) -> None:
    manifest = {
        "method": args.method,
        "model_size": args.model_size,
        "model_path": str(args.model_path.resolve()),
        "prompt_file": str(args.prompt_file.resolve()),
        "prompt_key": "augmented_prompt",
        "num_prompts": len(rows),
        "num_samples": args.num_samples,
        "num_steps": args.num_steps,
        "num_frames": args.num_frames,
        "height": args.height,
        "width": args.width,
        "fps": args.fps,
        "guidance_scale": 1.0,
        "sigma_max": args.sigma_max,
        "base_seed": args.seed,
        "seed_rule": "base_seed + prompt_index * num_samples + sample_index",
        "status": "running",
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def encode_prompts(model_dir: Path, prompts: list[str], device: torch.device) -> list[torch.Tensor]:
    from transformers import AutoTokenizer, UMT5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    encoder = UMT5EncoderModel.from_pretrained(
        model_dir / "text_encoder", torch_dtype=torch.bfloat16, local_files_only=True
    ).eval().to(device)
    embeddings = []
    for start in range(0, len(prompts), 4):
        batch = prompts[start : start + 4]
        tokens = tokenizer(
            batch, add_special_tokens=True, padding="max_length", truncation=True,
            max_length=512, return_attention_mask=True, return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = encoder(
                input_ids=tokens.input_ids.to(device),
                attention_mask=tokens.attention_mask.to(device),
            ).last_hidden_state
        hidden = hidden * tokens.attention_mask.to(device).unsqueeze(-1).to(hidden.dtype)
        embeddings.extend(t.cpu().contiguous() for t in hidden)
    del encoder, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return embeddings


def generate_anyflow(args: argparse.Namespace, assigned: list[tuple[int, dict]], device: torch.device) -> None:
    from diffusers import AutoencoderKLWan
    from far.models.transformer_far_wan_model import FAR_Wan_Transformer3DModel
    from far.pipelines.pipeline_wan_anyflow import WanAnyFlowPipeline
    from far.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
    from third_party.imaginaire.utils.io import save_image_or_video
    from transformers import AutoTokenizer, UMT5EncoderModel

    transformer = FAR_Wan_Transformer3DModel.from_pretrained(
        args.model_path, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    scheduler = FlowMapDiscreteScheduler.from_pretrained(
        args.model_path, subfolder="scheduler", local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path / "tokenizer", local_files_only=True
    )
    text_encoder = UMT5EncoderModel.from_pretrained(
        args.model_path / "text_encoder", torch_dtype=torch.bfloat16, local_files_only=True
    )
    vae = AutoencoderKLWan.from_pretrained(
        args.model_path, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe = WanAnyFlowPipeline(
        tokenizer=tokenizer, text_encoder=text_encoder, transformer=transformer,
        vae=vae, scheduler=scheduler,
    ).to(device)

    for prompt_index, row in assigned:
        prompt = row["augmented_prompt"]
        original = row["prompt"]
        for sample_index in range(args.num_samples):
            output = video_path(args.output_dir, original, sample_index)
            if output.is_file() and output.stat().st_size > 0:
                continue
            seed = args.seed + prompt_index * args.num_samples + sample_index
            video = pipe(
                prompt=prompt,
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                num_inference_steps=args.num_steps,
                guidance_scale=1.0,
                generator=torch.Generator(device=device).manual_seed(seed),
            ).frames[0]
            video = torch.as_tensor(video).permute(3, 0, 1, 2).contiguous()
            save_image_or_video(video, str(output), fps=args.fps)
            print(f"saved {output.name} seed={seed}", flush=True)


def generate_rcm(args: argparse.Namespace, assigned: list[tuple[int, dict]], device: torch.device) -> None:
    from einops import rearrange, repeat
    from third_party.imaginaire.lazy_config import LazyCall as L, instantiate
    from third_party.imaginaire.utils.io import save_image_or_video
    from method.backbones.wan21 import WanModel
    from method.backbones.vae import Wan2pt1VAEInterface
    from method.runtime.model_utils import init_weights_on_device, load_state_dict

    if args.vae_path is None or args.text_model is None:
        raise ValueError("rCM generation requires --vae-path and --text-model")
    prompts = [row["augmented_prompt"] for _, row in assigned]
    embeddings = encode_prompts(args.text_model, prompts, device)

    if args.model_size == "1.3B":
        config = L(WanModel)(
            dim=1536, eps=1e-6, ffn_dim=8960, freq_dim=256, in_dim=16,
            model_type="t2v", num_heads=12, num_layers=30, out_dim=16, text_len=512,
        )
    else:
        config = L(WanModel)(
            dim=5120, eps=1e-6, ffn_dim=13824, freq_dim=256, in_dim=16,
            model_type="t2v", num_heads=40, num_layers=40, out_dim=16, text_len=512,
        )
    with init_weights_on_device():
        net = instantiate(config).eval()
    state_dict = load_state_dict(str(args.model_path))
    if set(state_dict) == {"net"} and isinstance(state_dict["net"], dict):
        state_dict = state_dict["net"]
    training_counters = {
        "accum_video_sample_counter", "accum_image_sample_counter",
        "accum_iteration", "accum_train_in_hours",
    }
    compatible = {}
    for key, value in state_dict.items():
        model_key = key.removeprefix("net.")
        if model_key not in training_counters:
            compatible[model_key] = value
    incompatible = net.load_state_dict(compatible, strict=False, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"rCM checkpoint mismatch: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    del state_dict, compatible
    net.to(device=device, dtype=torch.bfloat16)
    tokenizer = Wan2pt1VAEInterface(vae_pth=str(args.vae_path))
    latent_frames = tokenizer.get_latent_num_frames(args.num_frames)
    state_shape = [tokenizer.latent_ch, latent_frames,
                   args.height // tokenizer.spatial_compression_factor,
                   args.width // tokenizer.spatial_compression_factor]
    # Match the rCM paper's Wan evaluation schedule.  The paper defines the
    # four-step trajectory as [atan(sigma_max), 1.3, 1.0, 0.6, 0] and uses
    # prefixes for 1/2/3-step sampling.
    mid_t = [1.3, 1.0, 0.6][: args.num_steps - 1]
    t_steps = torch.tensor(
        [math.atan(args.sigma_max), *mid_t, 0], dtype=torch.float64, device=device
    )
    t_steps = torch.sin(t_steps) / (torch.cos(t_steps) + torch.sin(t_steps))

    for (prompt_index, row), embedding in zip(assigned, embeddings, strict=True):
        condition = {"crossattn_emb": repeat(
            embedding.unsqueeze(0).to(device=device, dtype=torch.bfloat16),
            "b l d -> (k b) l d", k=1,
        )}
        for sample_index in range(args.num_samples):
            output = video_path(args.output_dir, row["prompt"], sample_index)
            if output.is_file() and output.stat().st_size > 0:
                continue
            seed = args.seed + prompt_index * args.num_samples + sample_index
            generator = torch.Generator(device=device).manual_seed(seed)
            noise = torch.randn(1, *state_shape, dtype=torch.float32, device=device, generator=generator)
            x = noise.to(torch.float64) * t_steps[0]
            ones = torch.ones(1, 1, device=device, dtype=torch.float64)
            with torch.inference_mode():
                for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
                    v_pred = net(
                        x_B_C_T_H_W=x.to(dtype=torch.bfloat16),
                        timesteps_B_T=(t_cur.float() * ones * 1000).to(dtype=torch.bfloat16),
                        **condition,
                    ).to(torch.float64)
                    x = (1 - t_next) * (x - t_cur * v_pred) + t_next * torch.randn(
                        x.shape, dtype=torch.float32, device=device, generator=generator
                    )
            video = tokenizer.decode(x.float())
            video = ((video[0].float().cpu().clamp(-1, 1) + 1) / 2).contiguous()
            save_image_or_video(rearrange(video, "c t h w -> c t h w"), str(output), fps=args.fps)
            print(f"saved {output.name} seed={seed}", flush=True)
            del noise, x, video
            torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    if args.num_steps not in (1, 2, 3, 4):
        raise ValueError("num-steps must be in 1..4")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    rows = load_rows(args.prompt_file.resolve(), args.limit)
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        write_manifest(args, rows)
    assigned = [(index, row) for index, row in enumerate(rows) if index % world_size == rank]
    print(f"rank={rank}/{world_size} assigned={len(assigned)}/{len(rows)}", flush=True)
    if args.method == "anyflow":
        generate_anyflow(args, assigned, device)
    else:
        generate_rcm(args, assigned, device)
    (args.output_dir / f".rank-{rank:02d}.done").write_text(str(len(assigned)), encoding="utf-8")


if __name__ == "__main__":
    main()
