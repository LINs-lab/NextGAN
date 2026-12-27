"""Four-evaluation, EMA FL2VA generation with public MiniMax-H3 video and audio VAEs."""

import json

import av
import torch
import torch.distributed as dist
from diffusers.modular_pipelines.minimax_h3.decoders import (
    MiniMaxH3AfterDenoiseStep,
    MiniMaxH3AudioDecodeStep,
    MiniMaxH3VideoDecodeStep,
)
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from diffusers.utils.export_utils import encode_video

from nextgan.generation import generate
from nextgan.representation import options_for_batch, prepare_modality_batch
from scripts.mp4 import repair_zero_mdat

from .codec import components
from .model import prepare_condition


@torch.no_grad()
def sample(model, model_path, batch, output, device, seed=932771084):
    rng = torch.Generator(device=device).manual_seed(seed)
    options = options_for_batch(model.options, batch)
    batch = prepare_modality_batch(batch, modality_mode=options["modality_mode"])
    batch = prepare_condition(batch, generator=rng, condition_t=0.999)
    original = {k: p.detach().clone() for k, p in model.ema_params.items()}
    try:
        for name, p in model.ema_params.items():
            p.copy_(model.ema[name])
        generated = generate(
            model,
            batch,
            generator=rng,
            schedule_generator=rng,
            extras={},
            num_steps=4,
            options=options,
            with_grad=False,
        )
    finally:
        for name, p in model.ema_params.items():
            p.copy_(original[name])
    if generated.nfe != 4:
        raise RuntimeError("FL2VA sampling must use four generator evaluations")
    if dist.get_rank() == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        pipe = components(model_path, device, encode=False)
        state = PipelineState(
            dict(
                batch,
                latents=generated.state.video[0],
                audio_latents=generated.state.audio[0],
                num_condition_video_rows=0,
                num_condition_audio_rows=0,
                output_type="np",
            )
        )
        for block in (MiniMaxH3AfterDenoiseStep(), MiniMaxH3VideoDecodeStep(), MiniMaxH3AudioDecodeStep()):
            _, state = block(pipe, state)
        videos, audio = state.get("videos")[0], state.get("audio")[0]
        temp = output.with_suffix(".partial.mp4")
        encode_video(videos, fps=24, output_path=str(temp), audio=audio, audio_sample_rate=32000)
        repair_zero_mdat(temp)
        with av.open(str(temp)) as media:
            vs, audio_stream = media.streams.video[0], media.streams.audio[0]
            nvideo = nsamples = 0
            for frame in media.decode(video=0, audio=0):
                if isinstance(frame, av.VideoFrame):
                    nvideo += 1
                else:
                    nsamples += frame.samples
            width, height = vs.width, vs.height
            channels, rate = audio_stream.codec_context.channels, audio_stream.rate
            if (
                nvideo != len(videos)
                or abs(nsamples - audio.shape[-1]) > 1024
                or rate != 32000
                or channels != 2
                or vs.average_rate != 24
            ):
                raise ValueError("Encoded AV streams differ from the decoded sample")
        temp.rename(output)
        output.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    sample_id=batch["sample_id"],
                    seed=seed,
                    nfe=4,
                    frames=len(videos),
                    width=width,
                    height=height,
                    sample_rate=32000,
                    channels=channels,
                    audio_samples=nsamples,
                    step=int(model.g_updates),
                ),
                indent=2,
            )
        )
    dist.barrier()
