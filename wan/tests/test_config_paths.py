"""Current recipe paths normalize; retired flat configuration names fail."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from third_party.imaginaire.utils.config_helper import get_config_module


ROOT = Path(__file__).resolve().parents[1]
MODULE = "method.configs.builders.nextgan2"
NATIVE_MODULE = "method.configs.experiments.rcm.registry_distill"


@pytest.mark.parametrize("path,expected", [
    ("method/configs/../configs/builders/nextgan2.py", MODULE),
    ("./method/configs/builders/nextgan2.py", MODULE),
    ("method/configs/builders/../builders/nextgan2.py", MODULE),
    (str(ROOT / "method/configs/../configs/builders/nextgan2.py"), MODULE),
    ("method/configs/experiments/rcm/../rcm/registry_distill.py", NATIVE_MODULE),
    (str(ROOT / "method/configs/experiments/rcm/registry_distill.py"), NATIVE_MODULE),
])
def test_repository_paths_normalize_before_module_resolution(path, expected, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert get_config_module(path) == expected


@pytest.mark.parametrize("path,expected", [
    ("method/configs/builders/nextgan2.py", MODULE),
    ("method/configs/experiments/nextgan2/wan21_1p3b.py", "method.configs.experiments.nextgan2.wan21_1p3b"),
    ("method/configs/experiments/rcm/registry_distill.py", NATIVE_MODULE),
])
def test_symlinked_workspace_accepts_current_and_native_paths(tmp_path, path, expected):
    workspace = tmp_path / "workspace"
    workspace.symlink_to(ROOT, target_is_directory=True)
    assert get_config_module(str(workspace / path)) == expected


def test_file_symlink_into_source_tree_is_resolved(tmp_path):
    recipe = tmp_path / "recipe.py"
    recipe.symlink_to(ROOT / "method/configs/builders/nextgan2.py")
    assert get_config_module(str(recipe)) == MODULE


def test_external_existing_file_is_rejected_without_import(tmp_path):
    external = tmp_path / "external.py"
    external.write_text("raise RuntimeError('must not execute external config')\n")
    with pytest.raises(ValueError, match="inside the video source root"):
        get_config_module(str(external))


@pytest.mark.parametrize("name", ["never_existed", "nextgan2_base"])
def test_symlinked_workspace_does_not_restore_unknown_or_retired_recipes(tmp_path, name):
    workspace = tmp_path / "workspace"
    workspace.symlink_to(ROOT, target_is_directory=True)
    with pytest.raises(AssertionError, match="not found"):
        get_config_module(str(workspace / f"rcm/configs/{name}.py"))


@pytest.mark.parametrize("path", ["method/configs/never_existed.py", "rcm/configs/never_existed.py"])
def test_unknown_repository_recipe_stays_rejected(path):
    with pytest.raises(AssertionError, match="not found"):
        get_config_module(path)


@pytest.mark.parametrize("path", [
    "nextgan/configs/builders/nextgan2.py",
    "nextgan/configs/experiments/nextgan2/wan21_1p3b.py",
    "nextgan/configs/experiments/rcm/registry_distill.py",
    "rcm/configs/registry_distill.py",
    "third_party/rcm/configs/registry_distill.py",
    "rcm/configs/builders/nextgan2.py",
    "third_party/rcm/configs/experiments/nextgan2/wan21_1p3b.py",
])
def test_former_namespace_paths_have_no_canonical_fallback(path):
    with pytest.raises(AssertionError, match="not found"):
        get_config_module(path)


def test_removed_package_absolute_path_has_no_method_fallback():
    with pytest.raises(AssertionError, match="not found"):
        get_config_module(str(ROOT / "nextgan/configs/builders/nextgan2.py"))


def test_old_source_directory_is_not_reinterpreted_as_the_current_tree():
    old_path = ROOT.parent / "video_rcm/nextgan/configs/builders/nextgan2.py"
    with pytest.raises(ValueError, match="inside the video source root"):
        get_config_module(str(old_path))


@pytest.mark.parametrize("kind", ["canonical_absolute", "experiment_absolute", "symlink", "normalized", "module"])
def test_preflight_cli_accepts_repository_paths_and_dotted_modules(tmp_path, kind):
    workspace = tmp_path / "workspace"
    workspace.symlink_to(ROOT, target_is_directory=True)
    configs = {
        "canonical_absolute": str(ROOT / "method/configs/builders/nextgan2.py"),
        "experiment_absolute": str(ROOT / "method/configs/experiments/nextgan2/wan21_1p3b.py"),
        "symlink": str(workspace / "method/configs/builders/nextgan2.py"),
        "normalized": "method/configs/../configs/builders/nextgan2.py",
        "module": MODULE,
    }
    result = subprocess.run(
        [sys.executable, "-m", "scripts.preflight", "--config", configs[kind], "--gpus", "32"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    # The shared Wan recipe learns one field per feature layer (7, 11 and 15).
    assert report["fields"] == 3 and report["query_space"] == "feature"
    assert report["global_batch"] == 16


@pytest.mark.parametrize("config", [
    "method/configs/nextgan2_base.py", "rcm.configs.nextgan2_base",
    "nextgan/configs/builders/nextgan2.py", "nextgan.configs.builders.nextgan2",
])
def test_preflight_cli_rejects_retired_configuration_names(config):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.preflight", "--config", config],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0
    assert "not found" in result.stderr or "ModuleNotFoundError" in result.stderr
