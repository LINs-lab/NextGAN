"""Build the fixed Wan 2.1 negative-prompt UMT5 embedding used for CFG."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, UMT5EncoderModel


WAN_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，"
    "静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
    "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，"
    "背景人很多，倒着走"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model / "tokenizer")
    encoder = UMT5EncoderModel.from_pretrained(
        args.model / "text_encoder",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval().to(args.device)
    # The Wan Diffusers checkpoint stores the shared token embedding, while
    # recent Transformers exposes a separate encoder.embed_tokens parameter.
    # Wan's official encoder uses the same shared matrix for both.
    if hasattr(encoder, "shared") and hasattr(encoder.encoder, "embed_tokens"):
        encoder.set_input_embeddings(encoder.shared)
    tokens = tokenizer(
        WAN_NEGATIVE_PROMPT,
        add_special_tokens=True,
        padding="max_length",
        truncation=True,
        max_length=512,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids = tokens.input_ids.to(args.device)
    attention_mask = tokens.attention_mask.to(args.device)
    embedding = encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
    ).last_hidden_state
    embedding = embedding * attention_mask.unsqueeze(-1).to(embedding.dtype)
    embedding = embedding.to(dtype=torch.bfloat16, device="cpu").contiguous()
    expected_shape = (1, 512, 4096)
    if tuple(embedding.shape) != expected_shape:
        raise ValueError(
            f"expected embedding shape {expected_shape}, got {tuple(embedding.shape)}"
        )
    finite = bool(torch.isfinite(embedding).all())
    nonzero = bool(torch.any(embedding != 0))
    print(f"embedding_stats finite={finite} nonzero={nonzero}")
    if not finite or not nonzero:
        raise ValueError("generated embedding is invalid")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embedding, args.output)
    print(
        f"saved {args.output}: shape={tuple(embedding.shape)} "
        f"dtype={embedding.dtype}"
    )


if __name__ == "__main__":
    main()
