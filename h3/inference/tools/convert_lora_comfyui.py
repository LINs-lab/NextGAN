#!/usr/bin/env python3
"""Lossless native NextGAN H3 export -> ComfyUI H3 LoRA, CPU only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PROFILE = {
    "profile": "nextgan_rcm_fixed4",
    "steps": 4,
    "video_shift": 12.0,
    "audio_shift": 3.0,
    "intermediate_angles": [1.3, 1.0, 0.6],
}
TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
LINEAR = {"attn.to_out.0": "attn.out_proj", "ff.net.0.proj": "mlp.fc1", "ff.net.2": "mlp.fc2"}
KEY = re.compile(r"transformer_blocks\.(\d+)\.(.+)\.lora_([AB])$")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for c in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


def pairs_from_tensors(tensors, rank):
    blocks = {}
    for key, tensor in tensors.items():
        match = KEY.fullmatch(key)
        require(match is not None and match[2] in TARGETS, f"unsupported native key: {key}")
        require(
            tensor.ndim == 2 and tensor.is_floating_point() and bool(torch.isfinite(tensor).all()),
            f"invalid adapter tensor: {key}",
        )
        blocks.setdefault(int(match[1]), {}).setdefault(match[2], {})[match[3]] = tensor
    require(
        blocks and sorted(blocks) == list(range(len(blocks))), "noncontiguous/empty block inventory"
    )
    for n, modules in blocks.items():
        require(set(modules) == set(TARGETS), f"incomplete projection inventory in block {n}")
        for name, pair in modules.items():
            require(set(pair) == {"A", "B"}, f"unpaired projection: block {n} {name}")
            require(
                pair["A"].shape[0] == pair["B"].shape[1] == rank, f"rank mismatch: block {n} {name}"
            )
        q, k, v = (modules[f"attn.to_{s}"] for s in "qkv")
        require(
            q["A"].shape == k["A"].shape == v["A"].shape
            and q["B"].shape == k["B"].shape == v["B"].shape,
            "QKV shapes differ",
        )
        hidden, inner = q["A"].shape[1], q["B"].shape[0]
        out, fc1, fc2 = (modules[s] for s in LINEAR)
        require(
            out["A"].shape[1] == inner
            and out["B"].shape[0] == hidden
            and fc1["A"].shape[1] == hidden
            and fc2["B"].shape[0] == hidden
            and fc1["B"].shape[0] == 2 * fc2["A"].shape[1],
            "H3 projection geometry differs",
        )
    return blocks


def convert(blocks, alpha):
    result = {}
    for n, modules in sorted(blocks.items()):
        prefix = f"diffusion_model.blocks.{n}"
        qkv = [modules[f"attn.to_{s}"] for s in "qkv"]
        fused = prefix + ".attn.qkv_proj"
        result[fused + ".lora_A.weight"] = torch.cat([p["A"] for p in qkv]).contiguous()
        result[fused + ".lora_B.weight"] = torch.block_diag(*[p["B"] for p in qkv]).contiguous()
        # Preserve alpha/rank even when alpha != rank: (3 alpha)/(3 rank).
        result[fused + ".alpha"] = torch.tensor(3 * alpha, dtype=torch.float32)
        for source, target in LINEAR.items():
            pair = modules[source]
            b = pair["B"]
            if target == "mlp.fc1":
                half = b.shape[0] // 2
                b = torch.cat((b[half:], b[:half]))
            key = prefix + "." + target
            result[key + ".lora_A.weight"] = pair["A"].contiguous()
            result[key + ".lora_B.weight"] = b.contiguous()
            result[key + ".alpha"] = torch.tensor(alpha, dtype=torch.float32)
    return result


def verify_factors(blocks, get_tensor, alpha):
    """Exact inverse factor checks prove update preservation without allocating dense H3 deltas."""
    for n, modules in blocks.items():
        prefix = f"diffusion_model.blocks.{n}"
        a = get_tensor(prefix + ".attn.qkv_proj.lora_A.weight")
        b = get_tensor(prefix + ".attn.qkv_proj.lora_B.weight")
        for i, letter in enumerate("qkv"):
            pair = modules[f"attn.to_{letter}"]
            rank, rows = pair["A"].shape[0], pair["B"].shape[0]
            require(a.dtype == pair["A"].dtype and b.dtype == pair["B"].dtype, "QKV dtype changed")
            require(torch.equal(a[i * rank : (i + 1) * rank], pair["A"]), "QKV A factor changed")
            for j in range(3):
                sub = b[i * rows : (i + 1) * rows, j * rank : (j + 1) * rank]
                require(
                    torch.equal(sub, pair["B"]) if i == j else not bool(torch.count_nonzero(sub)),
                    "QKV block-diagonal factor changed",
                )
        require(
            get_tensor(prefix + ".attn.qkv_proj.alpha").item() == float(torch.tensor(3 * alpha)),
            "fused alpha changed",
        )
        for source, target in LINEAR.items():
            pair = modules[source]
            key = prefix + "." + target
            a, b = (get_tensor(key + f".lora_{letter}.weight") for letter in "AB")
            if target == "mlp.fc1":
                half = b.shape[0] // 2
                b = torch.cat((b[half:], b[:half]))
            require(
                a.dtype == pair["A"].dtype
                and b.dtype == pair["B"].dtype
                and torch.equal(a, pair["A"])
                and torch.equal(b, pair["B"]),
                "linear factors changed",
            )
            require(
                get_tensor(key + ".alpha").item() == float(torch.tensor(alpha)),
                "linear alpha changed",
            )


def save_streamed(blocks, alpha, path, metadata):
    """Write one block at a time; the standard safetensors reader verifies the result below."""
    dtype_names = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16"}
    header, offset = {"__metadata__": metadata}, 0
    for n, modules in sorted(blocks.items()):
        part = convert({n: modules}, alpha)
        verify_factors({n: modules}, part.__getitem__, alpha)
        for key, tensor in part.items():
            count = tensor.numel() * tensor.element_size()
            header[key] = {
                "dtype": dtype_names[tensor.dtype],
                "shape": list(tensor.shape),
                "data_offsets": [offset, offset + count],
            }
            offset += count
        del part
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("xb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for n, modules in sorted(blocks.items()):
            part = convert({n: modules}, alpha)
            for tensor in part.values():
                out.write(tensor.reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
            del part
        out.flush()
        os.fsync(out.fileno())
    return set(header) - {"__metadata__"}, sorted(
        {
            str(pair[letter].dtype)
            for modules in blocks.values()
            for pair in modules.values()
            for letter in ("A", "B")
        }
        | {str(torch.float32)}
    )


def convert_export(source, output, sampling_profile, streaming=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    require(not output.exists(), "output directory already exists")
    require(
        not output.is_relative_to(source) and not source.is_relative_to(output),
        "output overlaps source",
    )
    marker = json.loads((source / "COMPLETE.json").read_text())
    report = json.loads((source / "export_manifest.json").read_text())
    require(
        marker["manifest_sha256"] == digest(source / "export_manifest.json"),
        "source report checksum differs",
    )
    require(
        report["schema"] == "nextgan.native_lora_export.v1"
        and report["format"] == "nextgan_h3_native_lora",
        "requires a completed native NextGAN export",
    )
    variant = report["variant"]
    require(
        variant in {"fl2va", "ref2va"} and report["weights"] == "ema",
        "requires FL2VA or Ref2VA EMA",
    )
    if variant == "ref2va":
        require(
            report.get("base_partition") == "transformer_ref",
            "Ref2VA requires transformer_ref provenance",
        )
    if sampling_profile is None:
        require(variant == "fl2va", "the released fixed-four-step recipe requires FL2VA")
    else:
        profile = json.loads(Path(sampling_profile).read_text())
        require(profile.get("variant", "fl2va") == variant, "sampling profile variant differs")
        require(
            profile["source_manifest_sha256"] == report["source_manifest_sha256"]
            and profile["sampling"] == PROFILE,
            "sampling profile does not match checkpoint/profile",
        )
    require(report["generator_updates"] == report["ema_updates"] > 0, "EMA clock mismatch")
    require(type(report["generator_updates"]) is int, "generator updates must be an integer")
    filename = f"nextgan2-h3-{variant}.safetensors"
    rank, alpha = report["lora_rank"], report["lora_alpha"]
    require(
        type(rank) is int and rank > 0 and math.isfinite(alpha) and alpha > 0, "invalid rank/alpha"
    )
    model_path = source / "adapter_model.safetensors"
    source_sha = digest(model_path)
    require(
        source_sha == marker["output_sha256"] == report["output_sha256"],
        "source weights checksum differs",
    )
    with safe_open(str(model_path), framework="pt", device="cpu") as handle:
        meta = handle.metadata()
        for key in (
            "variant",
            "weights",
            "lora_rank",
            "lora_alpha",
            "source_manifest_sha256",
            "generator_updates",
        ):
            require(meta.get(key) == str(report[key]), f"source header/report mismatch: {key}")
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    require(len(tensors) == report["tensor_count"], "source tensor inventory differs")
    require(
        sum(t.numel() * t.element_size() for t in tensors.values())
        == report.get("output_tensor_bytes", report["selected_tensor_bytes"]),
        "source tensor byte count differs",
    )
    blocks = pairs_from_tensors(tensors, rank)
    if not streaming:
        converted = convert(blocks, alpha)
        verify_factors(blocks, converted.__getitem__, alpha)
    metadata = {
        key: str(report[key])
        for key in (
            "variant",
            "weights",
            "lora_rank",
            "lora_alpha",
            "base_model",
            "base_model_revision",
            "source_manifest_sha256",
            "generator_updates",
        )
    }
    metadata.update(
        format="pt",
        converted_layout="comfyui_minimax_h3",
        nextgan_format="comfyui_h3_lora_v1",
        block_count=str(len(blocks)),
        source_adapter_sha256=source_sha,
        sampling=json.dumps(PROFILE, sort_keys=True),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".nextgan-comfy-", dir=output.parent))
    try:
        path = staging / filename
        if streaming:
            expected_keys, tensor_dtypes = save_streamed(blocks, alpha, path, metadata)
        else:
            expected_keys = set(converted)
            tensor_dtypes = sorted({str(t.dtype) for t in converted.values()})
            save_file(converted, str(path), metadata=metadata)
            del converted
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            require(
                set(handle.keys()) == expected_keys and handle.metadata() == metadata,
                "saved inventory/header differs",
            )
            verify_factors(blocks, handle.get_tensor, alpha)
        require(digest(model_path) == source_sha, "source changed during conversion")
        result = {
            "schema": "nextgan.comfyui_conversion.v1",
            "variant": variant,
            "weights": "ema",
            "source_adapter_sha256": source_sha,
            "source_manifest_sha256": report["source_manifest_sha256"],
            "generator_updates": report["generator_updates"],
            "base_model_revision": report["base_model_revision"],
            "source_rank": rank,
            "source_alpha": alpha,
            "qkv_rank": 3 * rank,
            "qkv_alpha": 3 * alpha,
            "block_count": len(blocks),
            "weight_tensor_count": 8 * len(blocks),
            "alpha_count": 4 * len(blocks),
            "tensor_dtypes": tensor_dtypes,
            "sampling": PROFILE,
            "output_filename": filename,
            "output_bytes": path.stat().st_size,
            "output_sha256": digest(path),
            "verified_factor_inverse": True,
            "verified_saved_factor_inverse": True,
            "generation_tested": False,
            "conversion": "QKV block-diagonal fusion; SwiGLU B halves swapped; no dtype/rank reduction",
        }
        (staging / "conversion_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
        output.mkdir()
        try:
            for p in staging.iterdir():
                os.replace(p, output / p.name)
            (output / "COMPLETE.json").write_text(
                json.dumps(
                    {
                        "output_sha256": result["output_sha256"],
                        "manifest_sha256": digest(output / "conversion_manifest.json"),
                    }
                )
                + "\n"
            )
        except BaseException:
            shutil.rmtree(output)
            raise
    finally:
        shutil.rmtree(staging)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Completed native EMA export directory")
    parser.add_argument("--output", required=True, help="Fresh LOCAL filesystem directory")
    grid = parser.add_mutually_exclusive_group(required=True)
    grid.add_argument(
        "--sampling-profile", help="Verify the checkpoint against a pinned sampling profile"
    )
    grid.add_argument(
        "--fl2va-fixed4",
        action="store_true",
        help="Use the four-step FL2VA sampling grid for your own training checkpoint",
    )
    parser.add_argument(
        "--streaming", action="store_true", help="Bound fused tensor allocations to one block"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            convert_export(args.source, args.output, args.sampling_profile, args.streaming),
            indent=2,
        )
    )
