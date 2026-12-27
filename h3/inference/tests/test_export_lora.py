import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file

SPEC = importlib.util.spec_from_file_location(
    "export_lora", Path(__file__).parents[1] / "tools/export_lora.py"
)
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def seal(root):
    files = [
        {"path": p.relative_to(root / "weights").as_posix(), "size": p.stat().st_size}
        for p in sorted((root / "weights").rglob("*"))
        if p.is_file()
    ]
    hashes = [{**r, "sha256": tool.digest(root / "weights" / r["path"])} for r in files]
    manifest = {
        "schema_version": 2,
        "format": "dcp",
        "state": "full",
        "completed_steps": 7,
        "world_size": 1,
        "torch_version": str(torch.__version__),
        "components": {x: x for x in ("weights", "optimizer", "trainer")},
        "components_present": {x: True for x in ("weights", "optimizer", "trainer")},
        "fingerprints": {
            "component_integrity": {
                "weights": {
                    "file_count": len(files),
                    "total_bytes": sum(r["size"] for r in files),
                    "metadata_digest": tool.json_digest(files),
                    "digest": tool.json_digest(hashes),
                }
            }
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest))


def fixture(tmp_path, variant="fl2va", mutate=None):
    root = tmp_path / "source.dcp"
    root.mkdir()
    for component in ("optimizer", "trainer"):
        (root / component).mkdir()
        (root / component / "not_loaded").write_bytes(b"must never be read")
    names, raw, ema = [], {}, {}
    for tail in (
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "ff.net.0.proj",
        "ff.net.2",
    ):
        module = "transformer_blocks.0." + tail
        raw[module + ".weight"] = torch.zeros(6, 4)
        for letter, shape in (("A", (2, 4)), ("B", (6, 2))):
            name = module + ".lora_" + letter
            value = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
            raw[name] = value.to(torch.bfloat16)
            names.append(name)
            ema[f"shadow_{len(names) - 1:05d}"] = value + 0.25
    ema.update(
        initialized=torch.tensor(True),
        num_updates=torch.tensor(7),
        parameter_names_utf8=torch.tensor(list(json.dumps(names).encode()), dtype=torch.uint8),
    )
    state = {
        "model": {
            "transformer": raw,
            "ema": ema,
            "g_updates": torch.tensor(7),
            "d_updates": torch.tensor(7),
            "tracker": {"weight": torch.ones(17, 17)},
        }
    }
    if mutate:
        mutate(state)
    dcp.save(state, checkpoint_id=root / "weights")
    seal(root)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "variant": variant,
                "model_revision": "test-revision",
                "nextgan2": {"lora_rank": 2, "lora_alpha": 4.0},
            }
        )
    )
    return root, config, raw, ema, names


@pytest.mark.parametrize("variant", ["fl2va", "ref2va"])
@pytest.mark.parametrize("mode", ["raw", "ema"])
def test_exact_native_export(tmp_path, variant, mode):
    root, config, raw, ema, names = fixture(tmp_path, variant)
    before = {str(p): tool.digest(p) for p in root.rglob("*") if p.is_file()}
    output = tmp_path / "export"
    report = tool.export(root, config, variant, mode, output, integrity="sha256")
    result = load_file(str(output / "adapter_model.safetensors"))
    assert set(result) == set(names)
    for i, name in enumerate(names):
        expected = raw[name] if mode == "raw" else ema[f"shadow_{i:05d}"]
        assert result[name].dtype == expected.dtype
        assert torch.equal(result[name], expected)
    assert report["lora_alpha"] == 4.0
    assert report["base_partition"] == ("transformer_ref" if variant == "ref2va" else "transformer")
    assert report["verified_roundtrip"]
    assert (output / "COMPLETE.json").is_file()
    assert before == {str(p): tool.digest(p) for p in root.rglob("*") if p.is_file()}


def test_converted_dtype_records_source_and_export_bytes(tmp_path):
    root, config, *_ = fixture(tmp_path)
    report = tool.export(root, config, "fl2va", "ema", tmp_path / "export", dtype="bf16")
    assert report["output_tensor_bytes"] * 2 == report["selected_tensor_bytes"]


def test_dry_run_reads_only_controls(tmp_path, monkeypatch):
    root, config, *_ = fixture(tmp_path)
    original = tool.load_selected
    selected = []

    def record(reader, meta, keys):
        selected.extend(keys)
        return original(reader, meta, keys)

    monkeypatch.setattr(tool, "load_selected", record)
    report = tool.export(root, config, "fl2va", "ema", dry_run=True)
    assert report["selected_tensor_bytes"] > 0
    assert all("shadow_" not in key and "lora_" not in key for key in selected)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda s: s["model"]["ema"].update(initialized=torch.tensor(False)), "initialized"),
        (lambda s: s["model"]["ema"].update(num_updates=torch.tensor(6)), "counter"),
        (lambda s: s["model"]["ema"].pop("shadow_00000"), "shadow inventory"),
        (lambda s: s["model"]["ema"].update(shadow_00000=torch.ones(3, 4)), "shape/dtype"),
        (
            lambda s: s["model"]["transformer"].pop("transformer_blocks.0.attn.to_q.lora_B"),
            "unpaired",
        ),
        (lambda s: s["model"].update(d_updates=torch.tensor(6)), "clock"),
        (
            lambda s: s["model"]["transformer"].update(
                **{"video_auxiliary_head.weight": torch.ones(2, 2)}
            ),
            "auxiliary",
        ),
    ],
)
def test_reject_invalid_checkpoint(tmp_path, mutation, match):
    root, config, *_ = fixture(tmp_path, mutate=mutation)
    with pytest.raises(ValueError, match=match):
        tool.export(root, config, "fl2va", "ema", tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_duplicate_ema_names_rejected(tmp_path):
    def mutate(s):
        s["model"]["ema"]["parameter_names_utf8"] = torch.tensor(
            list(json.dumps(["x", "x"]).encode()), dtype=torch.uint8
        )

    root, config, *_ = fixture(tmp_path, mutate=mutate)
    with pytest.raises(ValueError, match="duplicate"):
        tool.export(root, config, "fl2va", "ema", dry_run=True)


def test_nonfinite_rejected(tmp_path):
    def mutate(s):
        s["model"]["ema"]["shadow_00000"][0, 0] = float("nan")

    root, config, *_ = fixture(tmp_path, mutate=mutate)
    with pytest.raises(ValueError, match="nonfinite"):
        tool.export(root, config, "fl2va", "ema", tmp_path / "export")


def test_config_and_output_guards(tmp_path):
    root, config, *_ = fixture(tmp_path)
    with pytest.raises(ValueError, match="variant"):
        tool.export(root, config, "ref2va", "raw", dry_run=True)
    spec = json.loads(config.read_text())
    spec["nextgan2"]["lora_rank"] = 3
    config.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="rank"):
        tool.export(root, config, "fl2va", "raw", dry_run=True)
    with pytest.raises(ValueError, match="overwrite"):
        tool.export(root, config, "fl2va", "raw", root)
    with pytest.raises(ValueError, match="outside"):
        tool.export(root, config, "fl2va", "raw", root / "export")


def test_inventory_and_commit_guards(tmp_path):
    root, config, *_ = fixture(tmp_path)
    (root / "weights" / "extra").write_bytes(b"x")
    with pytest.raises(ValueError, match="inventory"):
        tool.export(root, config, "fl2va", "raw", dry_run=True)
    (root / "weights" / "extra").unlink()
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["state"] = "weights"
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="full DCP"):
        tool.export(root, config, "fl2va", "raw", dry_run=True)


@pytest.mark.parametrize(
    "dtype,expected", [("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)]
)
def test_explicit_cast(tmp_path, dtype, expected):
    root, config, raw, ema, names = fixture(tmp_path)
    output = tmp_path / "export"
    tool.export(root, config, "fl2va", "ema", output, dtype=dtype)
    exported = load_file(str(output / "adapter_model.safetensors"))
    assert torch.equal(exported[names[0]], ema["shadow_00000"].to(expected))
    assert exported[names[0]].dtype == expected


def test_two_rank_shards_reconstructed_by_single_cpu_process(tmp_path):
    import os
    import socket
    import subprocess
    import sys

    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
    )
    worker = Path(__file__).with_name("dcp_sharded_fixture.py")
    root = tmp_path / "sharded.dcp"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    processes = []
    try:
        for rank in range(2):
            rank_env = dict(
                env,
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT=str(port),
                RANK=str(rank),
                LOCAL_RANK=str(rank),
                WORLD_SIZE="2",
            )
            processes.append(
                subprocess.Popen(
                    [sys.executable, str(worker), str(root)],
                    env=rank_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for process in processes:
            stdout, stderr = process.communicate(timeout=35)
            assert process.returncode == 0, stdout + stderr
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait()
    assert len(list((root / "weights").glob("*.distcp"))) >= 2
    for mode in ("raw", "ema"):
        output = tmp_path / mode
        tool.export(root, tmp_path / "config.json", "ref2va", mode, output, integrity="sha256")
        values = load_file(str(output / "adapter_model.safetensors"))
        expected = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        expected = expected.to(torch.bfloat16) if mode == "raw" else expected + 0.25
        assert torch.equal(values["transformer_blocks.0.attn.to_q.lora_A"], expected)
