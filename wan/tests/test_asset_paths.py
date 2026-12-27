"""Asset defaults and shell overrides agree without downloading model files."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
DATASET = "datasets/Wan_datasets/Wan2.1_14B_480p_16:9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K"


def _environment():
    env = dict(os.environ)
    for name in ("RCM_DATA_ROOT", "WAN_ASSET_ROOT", "RCM_WAN_OUTPUT_DIR"):
        env.pop(name, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@pytest.mark.parametrize("custom_root", (False, True))
def test_python_asset_defaults_keep_values_types_and_import_time_scope(custom_root, tmp_path):
    env = _environment()
    expected_root = tmp_path / "assets with spaces" if custom_root else ROOT / "data"
    if custom_root:
        env["RCM_DATA_ROOT"] = str(expected_root)
    code = """
import json, os
from pathlib import Path
from method.configs import pretrained_paths as paths
before = str(paths.VIDEO_DATA_ROOT)
os.environ['RCM_DATA_ROOT'] = '/changed-after-import'
assert str(paths.VIDEO_DATA_ROOT) == before
assert isinstance(paths.WAN_NEGATIVE_EMBEDDING, Path)
assert isinstance(paths.WAN_1P3B_DIFFUSERS, Path)
assert isinstance(paths.WAN_250K_DATASET_ROOT, str)
for name in ('WAN_14B_DIFFUSERS', 'RCM_RELEASE_ROOT', 'WORSTCODER_RCM_WAN_ROOT', 'WORSTCODER_RCM_WAN_1P3B_480P'):
    assert not hasattr(paths, name)
for invalid in ('/absolute/model.pt', '../model.pt', 'models/../model.pt'):
    try:
        paths.video_asset_path(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError(invalid)
print(json.dumps({
    'root': before,
    'base_1p3b': str(paths.WAN_1P3B_BASE_DCP),
    'base_14b': str(paths.WAN_14B_BASE_DCP),
    'vae': str(paths.WAN_VAE_PTH),
    'negative': str(paths.WAN_NEGATIVE_EMBEDDING),
    'text': str(paths.WAN_1P3B_DIFFUSERS),
    'dataset': paths.WAN_250K_DATASET_ROOT,
    'joined': paths.video_asset_path('nested/model.pt'),
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env,
        text=True, capture_output=True, check=True,
    )
    actual = json.loads(result.stdout)
    native = expected_root / "pretrained/wan_base/native"
    assert actual == {
        "root": str(expected_root),
        "base_1p3b": str(native / "Wan2.1-T2V-1.3B.dcp"),
        "base_14b": str(native / "Wan2.1-T2V-14B.dcp"),
        "vae": str(native / "Wan2.1_VAE.pth"),
        "negative": str(native / "umT5_wan_negative_emb.pt"),
        "text": str(expected_root / "pretrained/wan_base/diffusers/Wan2.1-T2V-1.3B-Diffusers"),
        "dataset": str(expected_root / DATASET),
        "joined": str(expected_root / "nested/model.pt"),
    }


def _shell_workspace(tmp_path, script_name):
    workspace = tmp_path / "checkout with spaces"
    scripts = workspace / "scripts"
    scripts.mkdir(parents=True)
    script = scripts / script_name
    shutil.copy2(ROOT / "scripts" / script_name, script)
    binaries = tmp_path / "stub-bin"
    binaries.mkdir()
    log = tmp_path / "commands.jsonl"
    stub = (
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "name=Path(sys.argv[0]).name\n"
        "with open(os.environ['ASSET_TEST_LOG'], 'a') as handle:\n"
        "    handle.write(json.dumps({'name':name,'args':sys.argv[1:]})+'\\n')\n"
        "if name=='curl':\n"
        "    destination=Path(sys.argv[sys.argv.index('--output')+1])\n"
        "    destination.write_text('local test placeholder')\n"
    )
    for name in ("hf", "python", "curl", "sha256sum", "stat", "find"):
        path = binaries / name
        path.write_text(stub)
        path.chmod(0o755)
    env = _environment()
    env["PATH"] = str(binaries) + os.pathsep + env["PATH"]
    env["ASSET_TEST_LOG"] = str(log)
    return workspace, script, env, log


@pytest.mark.parametrize("mode", ("unset", "data_root", "explicit_override"))
def test_wan_preparation_respects_asset_root_precedence_without_network(mode, tmp_path):
    workspace, script, env, log = _shell_workspace(tmp_path, "prepare_wan_assets.sh")
    expected = workspace / "data/pretrained/wan_base"
    if mode != "unset":
        data_root = tmp_path / "shared data root"
        env["RCM_DATA_ROOT"] = str(data_root)
        expected = data_root / "pretrained/wan_base"
    if mode == "explicit_override":
        expected = tmp_path / "explicit Wan root"
        env["WAN_ASSET_ROOT"] = str(expected)
    subprocess.run(["bash", str(script)], cwd=tmp_path, env=env,
                   text=True, capture_output=True, check=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    downloads = [call["args"] for call in calls if call["name"] == "hf"]
    assert [args[args.index("--local-dir") + 1] for args in downloads] == [
        str(expected / "diffusers/Wan2.1-T2V-1.3B-Diffusers"),
        str(expected / "diffusers/Wan2.1-T2V-14B-Diffusers"),
    ]
    conversions = [call["args"] for call in calls if call["name"] == "python"]
    assert len(conversions) == 3
    assert all(args[args.index("--out-dir") + 1] == str(expected / "native")
               for args in conversions)
    assert [args[args.index("--model-name") + 1] for args in conversions] == [
        "Wan2.1-T2V-1.3B", "Wan2.1-T2V-14B", "Wan2.1-T2V-1.3B",
    ]


@pytest.mark.parametrize("mode", ("unset", "data_root", "explicit_override"))
def test_rcm_release_download_respects_separate_override_without_network(mode, tmp_path):
    workspace, script, env, log = _shell_workspace(tmp_path, "download_rcm_wan.sh")
    expected = workspace / "data/pretrained/rcm_trained/worstcoder-rcm-Wan"
    if mode != "unset":
        data_root = tmp_path / "shared data root"
        env["RCM_DATA_ROOT"] = str(data_root)
        expected = data_root / "pretrained/rcm_trained/worstcoder-rcm-Wan"
    if mode == "explicit_override":
        expected = tmp_path / "explicit rCM root"
        env["RCM_WAN_OUTPUT_DIR"] = str(expected)
    env["HF_ENDPOINT"] = "https://example.invalid"
    subprocess.run(["bash", str(script)], cwd=tmp_path, env=env,
                   text=True, capture_output=True, check=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    download, = [call["args"] for call in calls if call["name"] == "curl"]
    filename = "rCM_Wan2.1_T2V_1.3B_480p.pt"
    assert download[download.index("--output") + 1] == str(expected / (filename + ".partial"))
    assert download[-1] == "https://example.invalid/worstcoder/rcm-Wan/resolve/main/" + filename
    # The stub creates a tiny local placeholder; no network command executes.
    assert (expected / filename).read_text() == "local test placeholder"
