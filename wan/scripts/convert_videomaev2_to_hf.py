"""Convert the official VideoMAE V2 distilled ViT-B checkpoint to HF format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import VideoMAEConfig, VideoMAEModel, VideoMAEVideoProcessor


def _map_checkpoint(source: dict[str, torch.Tensor], model: VideoMAEModel):
    converted: dict[str, torch.Tensor] = {}
    converted["embeddings.patch_embeddings.projection.weight"] = source[
        "patch_embed.proj.weight"
    ]
    converted["embeddings.patch_embeddings.projection.bias"] = source[
        "patch_embed.proj.bias"
    ]

    for index in range(model.config.num_hidden_layers):
        src = f"blocks.{index}"
        dst = f"encoder.layer.{index}"
        qkv = source[f"{src}.attn.qkv.weight"]
        query, key, value = qkv.chunk(3, dim=0)
        converted[f"{dst}.attention.attention.query.weight"] = query
        converted[f"{dst}.attention.attention.key.weight"] = key
        converted[f"{dst}.attention.attention.value.weight"] = value
        converted[f"{dst}.attention.attention.q_bias"] = source[
            f"{src}.attn.q_bias"
        ]
        converted[f"{dst}.attention.attention.v_bias"] = source[
            f"{src}.attn.v_bias"
        ]
        converted[f"{dst}.attention.output.dense.weight"] = source[
            f"{src}.attn.proj.weight"
        ]
        converted[f"{dst}.attention.output.dense.bias"] = source[
            f"{src}.attn.proj.bias"
        ]
        converted[f"{dst}.intermediate.dense.weight"] = source[
            f"{src}.mlp.fc1.weight"
        ]
        converted[f"{dst}.intermediate.dense.bias"] = source[
            f"{src}.mlp.fc1.bias"
        ]
        converted[f"{dst}.output.dense.weight"] = source[
            f"{src}.mlp.fc2.weight"
        ]
        converted[f"{dst}.output.dense.bias"] = source[
            f"{src}.mlp.fc2.bias"
        ]
        converted[f"{dst}.layernorm_before.weight"] = source[
            f"{src}.norm1.weight"
        ]
        converted[f"{dst}.layernorm_before.bias"] = source[f"{src}.norm1.bias"]
        converted[f"{dst}.layernorm_after.weight"] = source[
            f"{src}.norm2.weight"
        ]
        converted[f"{dst}.layernorm_after.bias"] = source[f"{src}.norm2.bias"]

    # The official distilled model uses mean-pooling plus fc_norm. Our
    # representor consumes patch tokens, so apply that learned normalization
    # independently to every output token.
    converted["layernorm.weight"] = source["fc_norm.weight"]
    converted["layernorm.bias"] = source["fc_norm.bias"]
    return converted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    source = payload.get("module", payload.get("model", payload))
    if not isinstance(source, dict):
        raise TypeError("VideoMAE V2 checkpoint does not contain a state dict")

    config = VideoMAEConfig(
        image_size=224,
        patch_size=16,
        num_frames=16,
        tubelet_size=2,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        qkv_bias=True,
        layer_norm_eps=1e-6,
        use_mean_pooling=False,
    )
    model = VideoMAEModel(config)
    converted = _map_checkpoint(source, model)
    result = model.load_state_dict(converted, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Non-strict conversion result: {result}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    processor = VideoMAEVideoProcessor(
        do_resize=True,
        size={"shortest_edge": 224},
        do_center_crop=True,
        crop_size={"height": 224, "width": 224},
        do_normalize=True,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    processor.save_pretrained(args.output_dir)
    metadata = {
        "source": "OpenGVLab/VideoMAE2 distill/vit_b_k710_dl_from_giant.pth",
        "source_sha256": "8141a6955e0700d11bf15928fe6d61e5cfe482606fed8cfdddb1b922c0fd88ec",
        "architecture": "VideoMAE V2 distilled ViT-Base",
        "dataset": "Kinetics-710",
        "teacher": "VideoMAE V2 ViT-Giant",
        "conversion": "Official fused QKV split into Hugging Face VideoMAEModel encoder weights",
    }
    (args.output_dir / "conversion_info.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
