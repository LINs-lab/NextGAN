#!/usr/bin/env python3
"""Offline, CPU-only adapter export from H3 FSDP2 and schema-v2 DCP checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from safetensors import safe_open
from safetensors.torch import save_file

RAW = "model.transformer."
EMA = "model.ema."
TARGET = re.compile(
    r"transformer_blocks\.\d+\.(?:attn\.(?:to_[qkv]|to_qkv|to_out\.0)|"
    r"ff\.net\.(?:0\.proj|2))\.lora_([AB])$"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def inside(root, relative):
    require(
        isinstance(relative, str) and relative and not Path(relative).is_absolute(),
        "component path must be relative",
    )
    path = (root / relative).resolve()
    require(path.is_relative_to(root) and path != root, "component path escapes checkpoint")
    return path


def inspect_source(source, integrity):
    source = Path(source).resolve()
    require(source.is_dir(), "checkpoint directory does not exist")
    require(not source.name.endswith((".incomplete", ".tmp")), "checkpoint is incomplete")
    manifest_path = source / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    require(
        manifest.get("schema_version") == 2
        and manifest.get("format") == "dcp"
        and manifest.get("state") == "full",
        "requires a committed schema-v2 full DCP checkpoint",
    )
    require(
        type(manifest.get("completed_steps")) is int and manifest["completed_steps"] >= 0,
        "invalid completed_steps",
    )
    for component in ("weights", "optimizer", "trainer"):
        require(
            manifest.get("components_present", {}).get(component) is True,
            f"full checkpoint missing {component}",
        )
        require(
            inside(source, manifest.get("components", {}).get(component, component)).is_dir(),
            f"missing {component} directory",
        )
    weights = inside(source, manifest.get("components", {}).get("weights", "weights"))
    saved = manifest.get("fingerprints", {}).get("component_integrity", {}).get("weights")
    require(isinstance(saved, dict), "missing committed weights integrity record")
    files, hashed = [], []
    for path in sorted(weights.rglob("*")):
        if path.is_file():
            require(not path.is_symlink(), "symlink in weights component")
            row = {"path": path.relative_to(weights).as_posix(), "size": path.stat().st_size}
            files.append(row)
            if integrity == "sha256":
                hashed.append({**row, "sha256": digest(path)})
    files.sort(key=lambda row: row["path"])
    hashed.sort(key=lambda row: row["path"])
    require(
        saved.get("file_count") == len(files)
        and saved.get("total_bytes") == sum(row["size"] for row in files)
        and saved.get("metadata_digest") == json_digest(files),
        "weights file inventory differs from manifest",
    )
    if integrity == "sha256":
        require(saved.get("digest") == json_digest(hashed), "weights SHA256 differs from manifest")
    reader = dcp.FileSystemReader(weights)
    metadata = reader.read_metadata()  # PyTorch DCP metadata uses pickle: trusted checkpoints only.
    return source, manifest, manifest_bytes, reader, metadata


def load_selected(reader, metadata, names):
    state = {}
    for name in names:
        entry = metadata.state_dict_metadata.get(name)
        require(isinstance(entry, dcp.TensorStorageMetadata), f"missing tensor: {name}")
        state[name] = torch.empty(tuple(entry.size), dtype=entry.properties.dtype, device="cpu")
    dcp.load(
        state,
        storage_reader=reader,
        planner=DefaultLoadPlanner(flatten_state_dict=False, allow_partial_load=False),
    )
    return state


def adapter_names(metadata):
    names = {}
    for key in metadata.state_dict_metadata:
        if key.startswith(RAW) and ".lora_" in key:
            name = key[len(RAW) :]
            require(TARGET.fullmatch(name) is not None, f"unsupported student adapter: {name}")
            names[name] = key
    require(names, "no student LoRA tensors found")
    return names


def validate_pairs(metadata, names, rank):
    modules = {name.rsplit(".lora_", 1)[0] for name in names}
    for module in modules:
        a, b = (names.get(module + ".lora_" + letter) for letter in "AB")
        require(a is not None and b is not None, f"unpaired LoRA module: {module}")
        am, bm = (metadata.state_dict_metadata[key] for key in (a, b))
        require(
            isinstance(am, dcp.TensorStorageMetadata) and isinstance(bm, dcp.TensorStorageMetadata),
            f"invalid LoRA metadata: {module}",
        )
        require(
            len(am.size) == len(bm.size) == 2 and am.size[0] == bm.size[1] == rank,
            f"LoRA shape/rank mismatch: {module}",
        )
        require(
            am.properties.dtype.is_floating_point and bm.properties.dtype.is_floating_point,
            f"non-floating adapter: {module}",
        )
        base = metadata.state_dict_metadata.get(RAW + module + ".weight")
        require(
            isinstance(base, dcp.TensorStorageMetadata)
            and tuple(base.size) == (bm.size[0], am.size[1]),
            f"base projection shape mismatch: {module}",
        )


def resolve_spec(config, variant):
    spec = json.loads(Path(config).read_text())
    require(spec.get("variant") == variant, "config variant differs from --variant")
    options = spec.get("nextgan2") or spec.get("nextgan") or spec.get("logistic")
    require(isinstance(options, dict), "config requires nextgan2, nextgan or logistic options")
    rank, alpha = options.get("lora_rank"), options.get("lora_alpha")
    require(type(rank) is int and rank > 0, "config requires explicit positive lora_rank")
    require(
        type(alpha) in (int, float) and math.isfinite(alpha) and alpha > 0,
        "config requires explicit positive lora_alpha (no inferred defaults)",
    )
    revision = spec.get("model_revision")
    require(isinstance(revision, str) and revision, "config requires model_revision")
    return {
        "variant": variant,
        "lora_rank": rank,
        "lora_alpha": float(alpha),
        "base_model": "MiniMaxAI/MiniMax-H3",
        "base_model_revision": revision,
        "base_partition": "transformer_ref" if variant == "ref2va" else "transformer",
        "config_sha256": digest(config),
        "identity_source": "explicit_config",
        "identity_note": "Variant, alpha and base revision are declared by config; DCP shapes do not prove their association.",
    }


def _training_export(source, spec, weights, integrity):
    """Read the committed FSDP2 checkpoint written by h3/training/fl2va/state.py."""
    source = Path(source).resolve()
    require(not source.name.endswith((".tmp", ".incomplete")), "incomplete checkpoint")
    require(integrity == "metadata", "trainer checkpoints have no committed per-shard digests")
    require(spec["variant"] == "fl2va", "the FSDP2 training entry produces FL2VA only")
    manifest_bytes = (source / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    require(manifest.get("version") == 1, "unknown training checkpoint version")
    require(manifest.get("identity", {}).get("recipe") == spec["config_sha256"],
            "checkpoint recipe differs from --config")
    step = manifest.get("step")
    require(type(step) is int and step > 0, "invalid training step")
    reader = dcp.FileSystemReader(inside(source, "tensors"))
    metadata = reader.read_metadata()
    controls = load_selected(reader, metadata, ["training.network.g_updates", "training.network.d_updates"])
    require(all(t.numel() == 1 and t.item() == step for t in controls.values()),
            "generator or critic clock differs from manifest")

    prefix = "training.network.transformer."
    shadow = "training.ema."
    state = metadata.state_dict_metadata
    params = {key.removeprefix(prefix): key for key in state if key.startswith(prefix)}
    require(params and all(TARGET.fullmatch(key) for key in params),
            "expected only trainable FL2VA LoRA factors in the transformer state")
    averages = {key.removeprefix(shadow): key for key in state if key.startswith(shadow)}
    require(params.keys() == averages.keys(), "EMA and trainable LoRA inventories differ")
    for name, key in params.items():
        a, b = state[key], state[averages[name]]
        other = name[:-1] + ("B" if name.endswith("A") else "A")
        require(other in params, f"unpaired projection: {name}")
        require(isinstance(a, dcp.TensorStorageMetadata) and isinstance(b, dcp.TensorStorageMetadata)
                and a.size == b.size and len(a.size) == 2
                and a.size[0 if name.endswith("A") else 1] == spec["lora_rank"]
                and a.properties.dtype.is_floating_point and b.properties.dtype == torch.float32,
                f"invalid projection shape or dtype: {name}")
    selected = averages if weights == "ema" else params
    spec["identity_source"] = "training_manifest"
    spec["identity_note"] = "The recipe digest and both update counters match the trainer manifest."
    return _export_plan(source, spec, manifest, manifest_bytes, reader, metadata, selected,
                        weights, integrity, step, step, step if weights == "ema" else None)



def plan_export(source, config, variant, weights, integrity):
    spec = resolve_spec(config, variant)
    if (Path(source) / "tensors").is_dir():
        return _training_export(source, spec, weights, integrity)
    source, manifest, manifest_bytes, reader, metadata = inspect_source(source, integrity)
    names = adapter_names(metadata)
    validate_pairs(metadata, names, spec["lora_rank"])
    controls = load_selected(reader, metadata, ["model.g_updates", "model.d_updates"])
    g, d = (int(controls[key].item()) for key in ("model.g_updates", "model.d_updates"))
    require(g >= 0 and d == manifest["completed_steps"], "training clock differs from manifest")
    require(
        not any(
            key.startswith(RAW + prefix)
            for key in metadata.state_dict_metadata
            for prefix in ("video_auxiliary_head.", "audio_auxiliary_head.")
        ),
        "auxiliary output heads present; LoRA-only export would omit generator parameters",
    )
    selected = dict(names)
    ema_updates = None
    if weights == "ema":
        header = load_selected(
            reader,
            metadata,
            [EMA + name for name in ("initialized", "num_updates", "parameter_names_utf8")],
        )
        require(bool(header[EMA + "initialized"].item()), "EMA has not been initialized")
        ema_updates = int(header[EMA + "num_updates"].item())
        require(ema_updates == g and ema_updates > 0, "EMA update counter differs from student")
        encoded = header[EMA + "parameter_names_utf8"]
        require(encoded.dtype == torch.uint8 and encoded.ndim == 1, "invalid EMA name encoding")
        order = json.loads(bytes(encoded.tolist()).decode("utf-8"))
        require(
            isinstance(order, list)
            and all(isinstance(name, str) for name in order)
            and len(order) == len(set(order)),
            "invalid/duplicate EMA parameter names",
        )
        require(set(order) == set(names), "EMA parameter set differs from student LoRA set")
        expected = {EMA + f"shadow_{index:05d}" for index in range(len(order))}
        actual = {key for key in metadata.state_dict_metadata if key.startswith(EMA + "shadow_")}
        require(actual == expected, "EMA shadow inventory differs from name mapping")
        selected = {name: EMA + f"shadow_{index:05d}" for index, name in enumerate(order)}
        for name, key in selected.items():
            shadow = metadata.state_dict_metadata[key]
            require(
                isinstance(shadow, dcp.TensorStorageMetadata)
                and tuple(shadow.size) == tuple(metadata.state_dict_metadata[names[name]].size)
                and shadow.properties.dtype == torch.float32,
                f"EMA shape/dtype mismatch: {name}",
            )
    return _export_plan(source, spec, manifest, manifest_bytes, reader, metadata, selected,
                        weights, integrity, manifest["completed_steps"], g, ema_updates)


def _export_plan(source, spec, manifest, manifest_bytes, reader, metadata, selected,
                 weights, integrity, steps, g, ema_updates):
    byte_count = sum(
        math.prod(metadata.state_dict_metadata[key].size)
        * metadata.state_dict_metadata[key].properties.dtype.itemsize
        for key in selected.values()
    )
    report = {
        **spec,
        "schema": "nextgan.native_lora_export.v1",
        "weights": weights,
        "completed_steps": steps,
        "generator_updates": g,
        "ema_updates": ema_updates,
        "source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_dcp_metadata_sha256": digest(Path(reader.path) / ".metadata"),
        "source_torch_version": manifest.get("torch_version"),
        "export_torch_version": str(torch.__version__),
        "integrity": integrity,
        "tensor_count": len(selected),
        "selected_tensor_bytes": byte_count,
        "estimated_working_bytes": 3 * byte_count,
        "tensor_mapping": dict(sorted(selected.items())),
        "format": "nextgan_h3_native_lora",
        "comfyui_converted": False,
    }
    return source, reader, metadata, manifest_bytes, selected, report


def export(
    source,
    config,
    variant,
    weights,
    output=None,
    integrity="metadata",
    dtype="preserve",
    dry_run=False,
):
    require(weights in {"raw", "ema"}, "weights must be raw or ema")
    require(dtype in {"preserve", "fp32", "bf16", "fp16"}, "invalid output dtype")
    if not dry_run:
        require(output is not None, "--output is required unless --dry-run")
        destination = Path(output).resolve()
        require(not destination.exists(), "output directory already exists; refusing overwrite")
        source_path = Path(source).resolve()
        require(
            not destination.is_relative_to(source_path)
            and not source_path.is_relative_to(destination),
            "output must be outside the checkpoint directory",
        )
    source, reader, metadata, manifest_bytes, selected, report = plan_export(
        source, config, variant, weights, integrity
    )
    report["output_dtype"] = dtype
    if dry_run:
        return report
    loaded = load_selected(reader, metadata, selected.values())
    tensors = {}
    cast = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype)
    for name, key in selected.items():
        tensor = loaded[key]
        require(bool(torch.isfinite(tensor).all()), f"nonfinite source tensor: {name}")
        tensor = tensor.to(dtype=cast or tensor.dtype).contiguous()
        require(
            bool(torch.isfinite(tensor).all()), f"nonfinite tensor after dtype conversion: {name}"
        )
        tensors[name] = tensor
    require(
        (source / "manifest.json").read_bytes() == manifest_bytes,
        "source manifest changed during export",
    )
    require(
        digest(Path(reader.path) / ".metadata") == report["source_dcp_metadata_sha256"],
        "DCP metadata changed during export",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".nextgan-export-", dir=destination.parent))
    try:
        model_file = staging / "adapter_model.safetensors"
        compact = {
            key: str(report[key])
            for key in (
                "format",
                "variant",
                "weights",
                "lora_rank",
                "lora_alpha",
                "base_model",
                "base_model_revision",
                "base_partition",
                "source_manifest_sha256",
                "generator_updates",
            )
        }
        save_file(tensors, str(model_file), metadata=compact)
        with safe_open(str(model_file), framework="pt", device="cpu") as handle:
            require(set(handle.keys()) == set(tensors), "saved key inventory differs")
            for name, tensor in tensors.items():
                saved = handle.get_tensor(name)
                require(
                    saved.dtype == tensor.dtype and torch.equal(saved, tensor),
                    f"saved tensor differs: {name}",
                )
        report["output_sha256"] = digest(model_file)
        report["output_bytes"] = model_file.stat().st_size
        report["output_tensor_bytes"] = sum(t.numel() * t.element_size() for t in tensors.values())
        report["verified_roundtrip"] = True
        (staging / "export_manifest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        # mkdir reserves destination without overwriting a concurrently created directory.
        destination.mkdir()
        try:
            for path in staging.iterdir():
                os.replace(path, destination / path.name)
            (destination / "COMPLETE.json").write_text(
                json.dumps(
                    {
                        "schema": report["schema"],
                        "output_sha256": report["output_sha256"],
                        "manifest_sha256": digest(destination / "export_manifest.json"),
                    }
                )
                + "\n"
            )
        except BaseException:
            shutil.rmtree(destination)
            raise
    finally:
        shutil.rmtree(staging)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", required=True, help="Exact committed checkpoint, not latest pointer"
    )
    parser.add_argument(
        "--config", required=True, help="Associated experiment JSON; never import training code"
    )
    parser.add_argument("--variant", required=True, choices=["fl2va", "ref2va"])
    parser.add_argument("--weights", required=True, choices=["raw", "ema"])
    parser.add_argument("--output", help="New output directory outside checkpoint")
    parser.add_argument("--integrity", choices=["metadata", "sha256"], default="metadata")
    parser.add_argument("--dtype", choices=["preserve", "fp32", "bf16", "fp16"], default="preserve")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect inventory and EMA controls without loading adapters",
    )
    args = parser.parse_args()
    try:
        result = export(
            args.checkpoint,
            args.config,
            args.variant,
            args.weights,
            args.output,
            args.integrity,
            args.dtype,
            args.dry_run,
        )
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"Export failed: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
