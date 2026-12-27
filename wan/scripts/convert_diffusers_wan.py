#!/usr/bin/env python3
"""Convert Wan 2.1 Diffusers weights to this repository's native format.

The transformer conversion is name-only except for flattening the patch
embedding kernel. The VAE conversion maps Diffusers stage/block names back to
RCM's sequential encoder/decoder layout.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import OrderedDict
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open


TRANSFORMER_RULES = [
    (r"^patch_embedding\.(.*)$", r"patch_embedding.\1"),
    (r"^condition_embedder\.text_embedder\.linear_1\.(.*)$", r"text_embedding.0.\1"),
    (r"^condition_embedder\.text_embedder\.linear_2\.(.*)$", r"text_embedding.2.\1"),
    (r"^condition_embedder\.time_embedder\.linear_1\.(.*)$", r"time_embedding.0.\1"),
    (r"^condition_embedder\.time_embedder\.linear_2\.(.*)$", r"time_embedding.2.\1"),
    (r"^condition_embedder\.time_proj\.(.*)$", r"time_projection.1.\1"),
    (r"^condition_embedder\.image_embedder\.norm1\.(.*)$", r"img_emb.proj.0.\1"),
    (r"^condition_embedder\.image_embedder\.ff\.net\.0\.proj\.(.*)$", r"img_emb.proj.1.\1"),
    (r"^condition_embedder\.image_embedder\.ff\.net\.2\.(.*)$", r"img_emb.proj.3.\1"),
    (r"^condition_embedder\.image_embedder\.norm2\.(.*)$", r"img_emb.proj.4.\1"),
    (r"^scale_shift_table$", r"head.modulation"),
    (r"^proj_out\.(.*)$", r"head.head.\1"),
    (r"^blocks\.(\d+)\.attn1\.to_q\.(.*)$", r"blocks.\1.self_attn.q.\2"),
    (r"^blocks\.(\d+)\.attn1\.to_k\.(.*)$", r"blocks.\1.self_attn.k.\2"),
    (r"^blocks\.(\d+)\.attn1\.to_v\.(.*)$", r"blocks.\1.self_attn.v.\2"),
    (r"^blocks\.(\d+)\.attn1\.to_out\.0\.(.*)$", r"blocks.\1.self_attn.o.\2"),
    (r"^blocks\.(\d+)\.attn1\.norm_q\.(.*)$", r"blocks.\1.self_attn.norm_q.\2"),
    (r"^blocks\.(\d+)\.attn1\.norm_k\.(.*)$", r"blocks.\1.self_attn.norm_k.\2"),
    (r"^blocks\.(\d+)\.attn2\.to_q\.(.*)$", r"blocks.\1.cross_attn.q.\2"),
    (r"^blocks\.(\d+)\.attn2\.to_k\.(.*)$", r"blocks.\1.cross_attn.k.\2"),
    (r"^blocks\.(\d+)\.attn2\.to_v\.(.*)$", r"blocks.\1.cross_attn.v.\2"),
    (r"^blocks\.(\d+)\.attn2\.to_out\.0\.(.*)$", r"blocks.\1.cross_attn.o.\2"),
    (r"^blocks\.(\d+)\.attn2\.norm_q\.(.*)$", r"blocks.\1.cross_attn.norm_q.\2"),
    (r"^blocks\.(\d+)\.attn2\.norm_k\.(.*)$", r"blocks.\1.cross_attn.norm_k.\2"),
    (r"^blocks\.(\d+)\.ffn\.net\.0\.proj\.(.*)$", r"blocks.\1.ffn.0.\2"),
    (r"^blocks\.(\d+)\.ffn\.net\.2\.(.*)$", r"blocks.\1.ffn.2.\2"),
    (r"^blocks\.(\d+)\.scale_shift_table$", r"blocks.\1.modulation"),
    (r"^blocks\.(\d+)\.norm2\.(.*)$", r"blocks.\1.norm3.\2"),
]


def _map_transformer_key(key: str) -> str:
    for pattern, replacement in TRANSFORMER_RULES:
        if re.match(pattern, key):
            return re.sub(pattern, replacement, key)
    raise KeyError(f"No Diffusers transformer mapping for {key}")


def _map_residual(prefix: str, sub: str) -> str:
    if sub == "norm1.gamma":
        return f"{prefix}.residual.0.gamma"
    if sub.startswith("conv1."):
        return f"{prefix}.residual.2.{sub[6:]}"
    if sub == "norm2.gamma":
        return f"{prefix}.residual.3.gamma"
    if sub.startswith("conv2."):
        return f"{prefix}.residual.6.{sub[6:]}"
    if sub.startswith("conv_shortcut."):
        return f"{prefix}.shortcut.{sub[14:]}"
    raise KeyError(f"Unknown VAE residual key: {prefix}.{sub}")


def _map_resample(prefix: str, sub: str) -> str:
    if sub.startswith("resample.1.") or sub.startswith("time_conv."):
        return f"{prefix}.{sub}"
    raise KeyError(f"Unknown VAE resample key: {prefix}.{sub}")


def _map_vae_key(key: str) -> str:
    m = re.match(r"^(quant_conv|post_quant_conv)\.(weight|bias)$", key)
    if m:
        return ("conv1" if m.group(1) == "quant_conv" else "conv2") + "." + m.group(2)
    m = re.match(r"^(encoder|decoder)\.conv_in\.(weight|bias)$", key)
    if m:
        return f"{m.group(1)}.conv1.{m.group(2)}"
    m = re.match(r"^(encoder|decoder)\.conv_out\.(weight|bias)$", key)
    if m:
        return f"{m.group(1)}.head.2.{m.group(2)}"
    m = re.match(r"^(encoder|decoder)\.norm_out\.gamma$", key)
    if m:
        return f"{m.group(1)}.head.0.gamma"
    m = re.match(r"^(encoder|decoder)\.mid_block\.resnets\.(\d+)\.(.*)$", key)
    if m:
        middle_index = int(m.group(2)) * 2
        return _map_residual(f"{m.group(1)}.middle.{middle_index}", m.group(3))
    m = re.match(r"^(encoder|decoder)\.mid_block\.attentions\.0\.(.*)$", key)
    if m:
        return f"{m.group(1)}.middle.1.{m.group(2)}"
    m = re.match(r"^encoder\.down_blocks\.(\d+)\.(.*)$", key)
    if m:
        prefix = f"encoder.downsamples.{m.group(1)}"
        if m.group(2).startswith(("resample.", "time_conv.")):
            return _map_resample(prefix, m.group(2))
        return _map_residual(prefix, m.group(2))
    m = re.match(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.*)$", key)
    if m:
        index = int(m.group(1)) * 4 + int(m.group(2))
        return _map_residual(f"decoder.upsamples.{index}", m.group(3))
    m = re.match(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.(.*)$", key)
    if m:
        return _map_resample(f"decoder.upsamples.{int(m.group(1)) * 4 + 3}", m.group(2))
    raise KeyError(f"No Diffusers VAE mapping for {key}")


def _read_safetensors(files: list[Path]) -> OrderedDict[str, torch.Tensor]:
    result: OrderedDict[str, torch.Tensor] = OrderedDict()
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key in result:
                    raise ValueError(f"Duplicate tensor key: {key}")
                result[key] = reader.get_tensor(key)
    return result


def convert_transformer(src: Path, out: Path, dcp_out: Path | None = None) -> None:
    index = src / "transformer/diffusion_pytorch_model.safetensors.index.json"
    files = sorted(src.glob("transformer/diffusion_pytorch_model-*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No transformer shards under {src / 'transformer'}")
    state = _read_safetensors(files)
    mapped = OrderedDict()
    for key, value in state.items():
        mapped_key = _map_transformer_key(key)
        if mapped_key in mapped:
            raise ValueError(f"Duplicate mapped transformer key: {mapped_key}")
        if key == "patch_embedding.weight":
            value = value.flatten(1)
        mapped[mapped_key] = value
    if index.exists():
        expected = set(json.loads(index.read_text())["weight_map"])
        if expected != set(state):
            raise ValueError("Transformer shards do not match their index file")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"net": mapped}, out)
    print(f"wrote {out} ({len(mapped)} tensors)")
    if dcp_out is not None:
        dcp.save({"net": mapped}, checkpoint_id=str(dcp_out))
        print(f"wrote {dcp_out}")


def convert_vae(src: Path, out: Path) -> None:
    files = [src / "vae/diffusion_pytorch_model.safetensors"]
    raw = _read_safetensors(files)
    mapped = OrderedDict()
    for key, value in raw.items():
        mapped_key = _map_vae_key(key)
        if mapped_key in mapped:
            raise ValueError(f"Duplicate mapped VAE key: {mapped_key}")
        mapped[mapped_key] = value
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mapped, out)
    print(f"wrote {out} ({len(mapped)} tensors)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diffusers", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--model-name",
        default="Wan2.1-T2V-1.3B",
        help="base filename for converted transformer outputs",
    )
    parser.add_argument("--transformer-only", action="store_true")
    parser.add_argument("--vae-only", action="store_true")
    parser.add_argument(
        "--to-dcp",
        action="store_true",
        help="also convert transformer .pth to DCP",
    )
    args = parser.parse_args()
    if args.transformer_only and args.vae_only:
        parser.error("--transformer-only and --vae-only are mutually exclusive")
    transformer_pth = args.out_dir / f"{args.model_name}-native.pth"
    vae_pth = args.out_dir / "Wan2.1_VAE.pth"
    if not args.vae_only:
        dcp = args.out_dir / f"{args.model_name}.dcp" if args.to_dcp else None
        convert_transformer(args.diffusers, transformer_pth, dcp)
    if not args.transformer_only:
        convert_vae(args.diffusers, vae_pth)


if __name__ == "__main__":
    main()
