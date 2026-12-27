import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


conversion = load_module("nextgan_conversion", ROOT / "tools/convert_lora_comfyui.py")
sampling = load_module("nextgan_sampling", ROOT / "comfyui/ComfyUI-NextGAN/sampling.py")


def native_tensors(dtype=torch.float32):
    generator = torch.Generator().manual_seed(719)
    geometry = {
        "attn.to_q": (8, 8),
        "attn.to_k": (8, 8),
        "attn.to_v": (8, 8),
        "attn.to_out.0": (8, 8),
        "ff.net.0.proj": (24, 8),
        "ff.net.2": (8, 12),
    }
    return {
        f"transformer_blocks.{i}.{name}.lora_{letter}": torch.randn(
            (2, columns) if letter == "A" else (rows, 2), generator=generator
        ).to(dtype)
        for i in range(2)
        for name, (rows, columns) in geometry.items()
        for letter in "AB"
    }


def make_export(path, alpha=3.0, updates=7000):
    path.mkdir()
    tensors = native_tensors()
    report = {
        "schema": "nextgan.native_lora_export.v1",
        "format": "nextgan_h3_native_lora",
        "variant": "fl2va",
        "weights": "ema",
        "lora_rank": 2,
        "lora_alpha": alpha,
        "base_model": "MiniMaxAI/MiniMax-H3",
        "base_model_revision": "test-revision",
        "source_manifest_sha256": "a" * 64,
        "generator_updates": updates,
        "ema_updates": updates,
        "tensor_count": len(tensors),
        "selected_tensor_bytes": sum(t.numel() * 4 for t in tensors.values()),
    }
    keys = (
        "variant",
        "weights",
        "lora_rank",
        "lora_alpha",
        "source_manifest_sha256",
        "generator_updates",
    )
    save_file(
        tensors, str(path / "adapter_model.safetensors"), metadata={k: str(report[k]) for k in keys}
    )
    report["output_sha256"] = conversion.digest(path / "adapter_model.safetensors")
    (path / "export_manifest.json").write_text(json.dumps(report))
    (path / "COMPLETE.json").write_text(
        json.dumps(
            {
                "output_sha256": report["output_sha256"],
                "manifest_sha256": conversion.digest(path / "export_manifest.json"),
            }
        )
    )
    profile = path.parent / "profile.json"
    profile.write_text(
        json.dumps({"source_manifest_sha256": "a" * 64, "sampling": conversion.PROFILE})
    )
    return tensors, profile


@pytest.mark.parametrize("alpha", [2.0, 3.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dense_update_equivalence(alpha, dtype):
    native = native_tensors(dtype)
    blocks = conversion.pairs_from_tensors(native, 2)
    out = conversion.convert(blocks, alpha)
    conversion.verify_factors(blocks, out.__getitem__, alpha)
    for i, modules in blocks.items():
        prefix = f"diffusion_model.blocks.{i}"
        for name, pair in modules.items():
            expected = pair["B"].float() @ pair["A"].float() * (alpha / 2)
            if name in ["attn.to_q", "attn.to_k", "attn.to_v"]:
                index = "qkv".index(name[-1])
                target = prefix + ".attn.qkv_proj"
                actual = (
                    out[target + ".lora_B.weight"].float() @ out[target + ".lora_A.weight"].float()
                )
                actual = actual[index * 8 : (index + 1) * 8] * (out[target + ".alpha"].item() / 6)
            else:
                target = prefix + "." + conversion.LINEAR[name]
                actual = (
                    out[target + ".lora_B.weight"].float() @ out[target + ".lora_A.weight"].float()
                )
                actual *= out[target + ".alpha"].item() / 2
                if name == "ff.net.0.proj":
                    actual = torch.cat((actual[12:], actual[:12]))
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("updates", [5000, 7000])
def test_complete_conversion_and_source_preservation(tmp_path, updates):
    source = tmp_path / "native"
    _, profile = make_export(source, updates=updates)
    before = {p.name: conversion.digest(p) for p in source.iterdir()}
    output = tmp_path / "comfy"
    report = conversion.convert_export(source, output, profile)
    assert report["output_filename"] == "nextgan2-h3-fl2va.safetensors"
    assert (output / report["output_filename"]).is_file()
    assert report["weight_tensor_count"] == 16 and report["alpha_count"] == 8
    assert report["qkv_alpha"] == 9 and report["qkv_rank"] == 6
    assert (output / "COMPLETE.json").is_file()
    assert before == {p.name: conversion.digest(p) for p in source.iterdir()}
    with pytest.raises(ValueError, match="already exists"):
        conversion.convert_export(source, output, profile)


def test_own_fl2va_checkpoint_uses_fixed_four_steps(tmp_path):
    source = tmp_path / "native"
    make_export(source, updates=13)
    report = conversion.convert_export(source, tmp_path / "comfy", None, streaming=True)
    assert report["sampling"] == conversion.PROFILE
    assert report["generator_updates"] == 13


def test_reject_wrong_profile_and_corrupt_source(tmp_path):
    source = tmp_path / "native"
    _, profile = make_export(source)
    profile.write_text(
        json.dumps({"source_manifest_sha256": "b" * 64, "sampling": conversion.PROFILE})
    )
    with pytest.raises(ValueError, match="sampling profile"):
        conversion.convert_export(source, tmp_path / "comfy", profile)
    profile.write_text(
        json.dumps({"source_manifest_sha256": "a" * 64, "sampling": conversion.PROFILE})
    )
    with (source / "adapter_model.safetensors").open("ab") as f:
        f.write(b"damage")
    with pytest.raises(ValueError, match="checksum"):
        conversion.convert_export(source, tmp_path / "comfy", profile)


def test_reject_incomplete_and_extra_projections():
    tensors = native_tensors()
    tensors.pop("transformer_blocks.0.attn.to_k.lora_A")
    with pytest.raises(ValueError, match="unpaired"):
        conversion.pairs_from_tensors(tensors, 2)
    tensors = native_tensors()
    tensors["token_refiner.refiner_blocks.0.attn.to_q.lora_A"] = torch.ones(2, 8)
    with pytest.raises(ValueError, match="unsupported"):
        conversion.pairs_from_tensors(tensors, 2)


def test_detect_qkv_cross_talk():
    blocks = conversion.pairs_from_tensors(native_tensors(), 2)
    out = conversion.convert(blocks, 3.0)
    out["diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight"][0, 2] = 1
    with pytest.raises(ValueError, match="block-diagonal"):
        conversion.verify_factors(blocks, out.__getitem__, 3.0)


def test_sampler_four_calls_fresh_noise_and_seed():
    calls = []

    def model(x, sigma, **kwargs):
        calls.append(x.clone())
        return x * 0.25 + 0.5

    model.model_sampling = SimpleNamespace(shift=12.0, audio_shift=3.0, noise_scale=1.0)

    def run(seed):
        return sampling.sample_nextgan(
            model, torch.zeros(1, 16), sampling.nextgan_sigmas(), {"seed": seed}
        )

    a = run(17)
    assert len(calls) == 4
    assert not torch.equal(calls[1], calls[2])
    torch.testing.assert_close(run(17), a, rtol=0, atol=0)
    assert not torch.equal(run(18), a)
    assert (
        sampling.nextgan_sigmas().tolist()[1] < 0.8
    )  # DMAD shifted-linear first interior is ~.973.


def test_sampler_rejects_untrained_grid_and_missing_seed():
    with pytest.raises(ValueError, match="fixed four-step grid"):
        sampling.sample_nextgan(None, torch.zeros(1, 1), torch.linspace(1, 0, 5), {"seed": 0})
    with pytest.raises(ValueError, match="requires a seed"):
        sampling.sample_nextgan(None, torch.zeros(1, 1), sampling.nextgan_sigmas())


def test_sampler_requires_the_fl2va_shifts():
    model = SimpleNamespace(
        model_sampling=SimpleNamespace(shift=1.0, audio_shift=3.0, noise_scale=1.0)
    )
    with pytest.raises(ValueError, match="shifts 12/3"):
        sampling.sample_nextgan(model, torch.zeros(1, 1), sampling.nextgan_sigmas(), {"seed": 0})


@pytest.mark.parametrize("streaming", [False, True])
def test_ref2va_requires_bound_profile_and_partition(tmp_path, streaming):
    source = tmp_path / "native"
    _, profile = make_export(source, updates=5000)
    report_path = source / "export_manifest.json"
    report = json.loads(report_path.read_text())
    report.update(variant="ref2va", base_partition="transformer_ref")
    model = source / "adapter_model.safetensors"
    tensors = load_file(str(model))
    keys = (
        "variant",
        "weights",
        "lora_rank",
        "lora_alpha",
        "source_manifest_sha256",
        "generator_updates",
    )
    save_file(tensors, str(model), metadata={k: str(report[k]) for k in keys})
    report["output_sha256"] = conversion.digest(model)

    def seal():
        report_path.write_text(json.dumps(report))
        (source / "COMPLETE.json").write_text(
            json.dumps(
                {
                    "output_sha256": report["output_sha256"],
                    "manifest_sha256": conversion.digest(report_path),
                }
            )
        )

    seal()
    with pytest.raises(ValueError, match="variant"):
        conversion.convert_export(source, tmp_path / "wrong-profile", profile)
    profile.write_text(
        json.dumps(
            {
                "variant": "ref2va",
                "source_manifest_sha256": "a" * 64,
                "sampling": conversion.PROFILE,
            }
        )
    )
    report["base_partition"] = "transformer"
    seal()
    with pytest.raises(ValueError, match="transformer_ref"):
        conversion.convert_export(source, tmp_path / "wrong-base", profile)
    report["base_partition"] = "transformer_ref"
    seal()
    out = tmp_path / "converted"
    result = conversion.convert_export(source, out, profile, streaming=streaming)
    assert result["variant"] == "ref2va"
    assert result["output_filename"] == "nextgan2-h3-ref2va.safetensors"
    assert result["verified_saved_factor_inverse"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_streamed_file_matches_dense_conversion(tmp_path, dtype):
    native = native_tensors(dtype)
    blocks = conversion.pairs_from_tensors(native, 2)
    expected = conversion.convert(blocks, 3.0)
    path = tmp_path / "streamed.safetensors"
    keys, dtypes = conversion.save_streamed(blocks, 3.0, path, {"test": "streaming"})
    saved = load_file(str(path))
    assert set(saved) == keys == set(expected)
    assert dtypes == sorted({str(t.dtype) for t in expected.values()})
    for key in saved:
        assert saved[key].dtype == expected[key].dtype
        torch.testing.assert_close(saved[key], expected[key], rtol=0, atol=0)
    conversion.verify_factors(blocks, saved.__getitem__, 3.0)


def test_training_export_and_workflow(tmp_path):
    """Exercise the trainer's DCP names, projection checks and both client workflows."""
    import torch.distributed.checkpoint as dcp
    from safetensors.torch import load_file

    exporter = load_module("trainer_export", ROOT / "tools/export_lora.py")
    config = tmp_path / "recipe.json"
    config.write_text(json.dumps({
        "variant": "fl2va", "model_revision": "fixture",
        "nextgan2": {"lora_rank": 2, "lora_alpha": 3.0},
    }))
    source = tmp_path / "checkpoint"
    source.mkdir()
    raw = native_tensors()
    ema = {key: value.float() * 0.5 for key, value in raw.items()}
    network = {"g_updates": torch.tensor(7), "d_updates": torch.tensor(7), "transformer": raw}
    dcp.save({"training": {"network": network, "ema": ema}}, checkpoint_id=source / "tensors")
    manifest = {"version": 1, "world": 1, "step": 7, "identity": {"recipe": exporter.digest(config)}}
    marker = source / "manifest.json"
    marker.write_text(json.dumps(manifest))
    native = tmp_path / "native"
    exporter.export(source, config, "fl2va", "ema", native)
    saved = load_file(str(native / "adapter_model.safetensors"))
    assert set(saved) == set(ema)
    for key in ema:
        torch.testing.assert_close(saved[key], ema[key], rtol=0, atol=0)
    report = conversion.convert_export(native, tmp_path / "converted", None, streaming=True)
    api = json.loads((ROOT / "workflows/fl2va.api.json").read_text())
    ui = json.loads((ROOT / "workflows/fl2va.json").read_text())
    assert api["2"]["inputs"]["lora_name"] == report["output_filename"]
    loader = next(n for n in ui["nodes"] if n["id"] == 2)
    assert loader["widgets_values"][0] == report["output_filename"]

    marker.write_text(json.dumps({**manifest, "step": 8}))
    with pytest.raises(ValueError, match="clock"):
        exporter.export(source, config, "fl2va", "ema", dry_run=True)
    marker.write_text(json.dumps({**manifest, "identity": {"recipe": "other"}}))
    with pytest.raises(ValueError, match="recipe"):
        exporter.export(source, config, "fl2va", "ema", dry_run=True)
