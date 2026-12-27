"""Encode JSONL clips with Diffusers' released FL2VA conditioner and VAEs."""

import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import torch
import torch.distributed as dist
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3ResizeStep
from diffusers.modular_pipelines.minimax_h3.encoders import (
    MiniMaxH3FL2VATextEncoderStep,
    MiniMaxH3KeyframeVaeEncoderStep,
    encode_vae_condition,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    audio_latent_num_frames,
)
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from PIL import Image

from .codec import components
from .data import bundle_path, digest


def ffmpeg(args):
    import imageio_ffmpeg

    command = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    return subprocess.check_output([command, "-v", "error", "-xerror", "-nostdin", *args])


@torch.inference_mode()
def encode(pipe, row, directory, device):
    video = str(directory / row["video"])
    if row.get("image"):
        first = Image.open(directory / row["image"]).convert("RGB")
    else:
        import io

        first = Image.open(
            io.BytesIO(ffmpeg(["-i", video, "-frames:v", "1", "-c:v", "png", "-f", "image2pipe", "-"]))
        ).convert("RGB")
    last = Image.open(directory / row["last_image"]).convert("RGB")
    frames = 124
    state = PipelineState(dict(image=first, last_image=last, prompt=row["prompt"], num_frames=frames))
    for block in (MiniMaxH3ResizeStep(), MiniMaxH3FL2VATextEncoderStep(), MiniMaxH3KeyframeVaeEncoderStep()):
        _, state = block(pipe, state)
    width, height = state.get("width"), state.get("height")
    pixels = ffmpeg(
        [
            "-i",
            video,
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"fps=24,scale={width}:{height}:flags=lanczos",
            "-frames:v",
            str(frames),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    if len(pixels) != width * height * frames * 3:
        raise ValueError(f"{row['sample_id']}: clip does not cover {frames} frames at 24 fps")
    pixels = torch.from_numpy(np.frombuffer(pixels, np.uint8).copy()).reshape(frames, height, width, 3)
    target = encode_vae_condition(
        pipe.vae,
        pixels.permute(3, 0, 1, 2)[None].to(device),
        pipe.pixel_mean,
        pipe.pixel_std,
        pipe.keyframe_encode_seed,
    )
    audio_frames = audio_latent_num_frames(frames)
    audio = ffmpeg(
        [
            "-i",
            video,
            "-map",
            "0:a:0",
            "-vn",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-t",
            str(frames / 24),
            "-f",
            "f32le",
            "-",
        ]
    )
    samples = torch.from_numpy(np.frombuffer(audio, "<f4").copy()).reshape(-1, 2).T[:, None].to(device)
    if samples.shape[-1] < int(frames / 24 * 32000) - 1:
        raise ValueError(f"{row['sample_id']}: soundtrack is shorter than the training window")
    samples = torch.nn.functional.pad(samples, (0, max(0, audio_frames * 800 - samples.shape[-1])))
    latent = pipe.audio_vae.encode(samples[..., : audio_frames * 800], return_dict=False)[0].mode().float()
    mean = latent.new_tensor(pipe.audio_vae.config.latents_mean).view(1, -1, 1)
    std = latent.new_tensor(pipe.audio_vae.config.latents_std).view(1, -1, 1)
    if latent.shape[-1] != audio_frames:
        raise ValueError("Audio VAE produced an unexpected time dimension")
    t, h, w = target.shape[-3:]
    patch = tuple(pipe.patch_size)
    layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        state.get("text_token_tags").cpu(),
        t,
        h,
        w,
        audio_frames,
        patch,
        2,
        2,
        0,
        keyframe_anchors=("first", "last"),
    )
    keys = (
        "position_ids",
        "token_tags",
        "video_indices",
        "audio_indices",
        "text_indices",
        "num_condition_video_rows",
        "num_condition_audio_rows",
    )
    return dict(
        **dict(zip(keys, layout, strict=True)),
        prompt_embeds=state.get("prompt_embeds")[0].cpu(),
        condition_video_rows=torch.cat(
            [patchify_video_latents(v, patch) for v in state.get("condition_latents")]
        ),
        target_video_rows=patchify_video_latents(target, patch),
        num_latent_frames=t,
        latent_height=h,
        latent_width=w,
        target_audio_rows=((latent - mean) / std).transpose(1, 2).flatten(0, 1).cpu(),
        num_audio_latents=audio_frames,
        audio_loss_mask=torch.ones(1),
    )


def prepare(args):
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl", device_id=device)
    try:
        rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
        rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
        ids = [row["sample_id"] for row in rows]
        if not ids or any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Provide a nonempty manifest with unique sample IDs")
        if rank == 0:
            args.cache.mkdir(parents=True, exist_ok=False)
        if distributed:
            dist.barrier()
        pipe = components(args.model, device, encode=True)
        for row in rows[rank::world]:
            path = bundle_path(args.cache, row["sample_id"])
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(encode(pipe, row, args.manifest.parent, device), path)
        if distributed:
            dist.barrier()
        if rank == 0:
            content = {sid: digest(bundle_path(args.cache, sid)) for sid in ids}
            metadata = dict(
                sample_ids=ids, completed=len(ids), hashes=content, source_sha256=digest(args.manifest)
            )
            with tempfile.NamedTemporaryFile("w", dir=args.cache, delete=False) as temp:
                json.dump(metadata, temp)
            os.replace(temp.name, args.cache / "manifest.json")
        if distributed:
            dist.barrier()
    finally:
        if distributed:
            dist.destroy_process_group()
