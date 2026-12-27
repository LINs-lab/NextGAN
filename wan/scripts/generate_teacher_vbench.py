#!/usr/bin/env python3
"""Generate Wan2.1 teacher videos for the VBench calibration subset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from einops import repeat

from third_party.imaginaire.lazy_config import LazyCall as L, instantiate
from third_party.imaginaire.utils import distributed
from third_party.imaginaire.utils.io import save_image_or_video
from method.backbones.wan21 import WanModel
from method.sampling.euler import FlowEulerSampler
from method.backbones.vae import Wan2pt1VAEInterface
from method.runtime.model_utils import init_weights_on_device, load_state_dict
from method.runtime.selective_activation_checkpoint import CheckpointMode, SACConfig
from scripts.generate_baseline_vbench import encode_prompts, video_path

NEGATIVE = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--vae-path", type=Path, required=True)
    p.add_argument("--text-model", type=Path, required=True)
    p.add_argument("--prompt-file", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-steps", type=int, default=50)
    p.add_argument("--guidance-scale", type=float, default=5.0)
    p.add_argument("--num-frames", type=int, default=81)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    distributed.init()
    rank, world = dist.get_rank(), dist.get_world_size()
    rows = json.loads(args.prompt_file.read_text(encoding="utf-8"))
    assigned = list(enumerate(rows))[rank::world]
    prompts = [row["augmented_prompt"] for _, row in assigned]
    pos = encode_prompts(args.text_model, prompts, torch.device("cuda"))
    neg = encode_prompts(args.text_model, [NEGATIVE], torch.device("cuda"))[0]
    cfg = L(WanModel)(dim=1536, eps=1e-6, ffn_dim=8960, freq_dim=256, in_dim=16,
                      model_type="t2v", num_heads=12, num_layers=30, out_dim=16, text_len=512,
                      sac_config=SACConfig(mode=CheckpointMode.NONE))
    with init_weights_on_device():
        net = instantiate(cfg).eval()
    state = load_state_dict(str(args.model_path))
    if set(state) == {"net"} and isinstance(state["net"], dict):
        state = state["net"]
    state = {k.removeprefix("net."): v for k, v in state.items() if not k.startswith("net.accum_")}
    net.load_state_dict(state, strict=True, assign=True)
    net.to(device="cuda", dtype=torch.bfloat16)
    vae = Wan2pt1VAEInterface(vae_pth=str(args.vae_path))
    latent_frames = vae.get_latent_num_frames(args.num_frames)
    shape = (1, vae.latent_ch, latent_frames, 60, 104)
    sampler = FlowEulerSampler(num_train_timesteps=1000, sigma_max=5000 / 5001, sigma_min=0.0)
    sampler.set_timesteps(args.num_steps, shift=5.0, device="cuda")
    ones = torch.ones(1, 1, device="cuda", dtype=torch.float64)
    for (idx, row), embedding in zip(assigned, pos, strict=True):
        for sample_index in range(1):
            out = video_path(args.output_dir, row["prompt"], sample_index)
            if out.is_file() and out.stat().st_size > 0:
                continue
            seed = args.seed + idx + sample_index
            gen = torch.Generator(device="cuda").manual_seed(seed)
            x = torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen).to(torch.float64)
            cond = {"crossattn_emb": embedding.to(device="cuda", dtype=torch.bfloat16).unsqueeze(0)}
            uncond = {"crossattn_emb": repeat(neg.to(device="cuda", dtype=torch.bfloat16).unsqueeze(0), "b l d -> (k b) l d", k=1)}
            for t in sampler.timesteps:
                tt = t * ones
                with torch.inference_mode():
                    vc = net(x_B_C_T_H_W=x.to(dtype=torch.bfloat16), timesteps_B_T=tt.to(dtype=torch.bfloat16), **cond).float()
                    vu = net(x_B_C_T_H_W=x.to(dtype=torch.bfloat16), timesteps_B_T=tt.to(dtype=torch.bfloat16), **uncond).float()
                x = sampler.step(vu + args.guidance_scale * (vc - vu), t, x)
            video = (vae.decode(x.float())[0].clamp(-1, 1) + 1) / 2
            save_image_or_video(video.contiguous().cpu(), str(out), fps=16)
    dist.barrier()


if __name__ == "__main__":
    main()
