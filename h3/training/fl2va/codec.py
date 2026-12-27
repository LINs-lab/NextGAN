"""Instantiate the public FL2VA blocks from local checkpoint component folders."""

import torch
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3Blocks,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    MiniMaxH3ModularPipeline,
)


def components(path, device, *, encode):
    pipeline = MiniMaxH3ModularPipeline(blocks=MiniMaxH3Blocks(), workflow="fl2va")
    named = {}
    for name, cls in (("vae", AutoencoderKLMiniMaxH3), ("audio_vae", AutoencoderKLMiniMaxH3Audio)):
        named[name] = cls.from_pretrained(
            str(path / name), torch_dtype=torch.float32, local_files_only=True
        ).to(device)
    if encode:
        from transformers import (
            AutoImageProcessor,
            Qwen2TokenizerFast,
            Qwen3VLForConditionalGeneration,
        )

        named.update(
            tokenizer=Qwen2TokenizerFast.from_pretrained(str(path / "tokenizer"), local_files_only=True),
            text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(
                str(path / "text_encoder"), dtype=torch.bfloat16, local_files_only=True
            ).to(device),
        )
    pipeline.update_components(**named)
    if encode:
        # FL2VA presents two still images to Qwen. Load just that processor,
        # using its released preprocessing config and the Pillow backend.
        image_processor = AutoImageProcessor.from_pretrained(
            str(path / "processor"), backend="pil", local_files_only=True
        )
        from transformers.processing_utils import ProcessorMixin

        class KeyframeProcessor:
            create_mm_token_type_ids = ProcessorMixin.create_mm_token_type_ids
            image_token_ids = [pipeline.tokenizer.convert_tokens_to_ids("<|image_pad|>")]
            video_token_ids = [pipeline.tokenizer.convert_tokens_to_ids("<|video_pad|>")]
            audio_token_ids = []

        pipeline.processor = KeyframeProcessor()
        pipeline.processor.image_processor = image_processor
    return pipeline
