"""Optional scoring entry points keep canonical imports and isolated setup."""

import builtins
import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
VISION_REWARD = "evaluation.vbench_text2video.eval_vision_reward"
SETUP = ROOT / "scripts/setup_vbench_offline.sh"


@pytest.fixture
def evaluator(monkeypatch):
    # Only the optional video reader/model libraries are replaced. Import the
    # real canonical distributed helper without initializing its process group.
    decord = ModuleType("decord")
    decord.VideoReader = object
    decord.cpu = object
    decord.bridge = object
    transformers = ModuleType("transformers")
    transformers.AutoModelForCausalLM = object
    transformers.AutoTokenizer = object
    monkeypatch.setitem(sys.modules, "decord", decord)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.delitem(sys.modules, VISION_REWARD, raising=False)
    original_import = builtins.__import__

    def canonical_import(name, *args, **kwargs):
        if name == "imaginaire" or name.startswith("imaginaire."):
            raise AssertionError("A deleted package alias was imported")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", canonical_import)
    return importlib.import_module(VISION_REWARD)


def test_optional_evaluator_imports_current_distributed_implementation(evaluator):
    canonical = importlib.import_module("third_party.imaginaire.utils.distributed")
    assert evaluator.distributed is canonical


def test_module_help_exits_before_distributed_or_model_initialization(
    evaluator, monkeypatch, capsys,
):
    def unexpected_init():
        raise AssertionError("CLI help initialized distributed execution")

    monkeypatch.setattr(evaluator.distributed, "init", unexpected_init)
    monkeypatch.setattr(sys, "argv", [VISION_REWARD, "--help"])
    with pytest.raises(SystemExit) as result:
        evaluator.main()
    assert result.value.code == 0
    assert "--model_path" in capsys.readouterr().out


@pytest.mark.parametrize("cache", [None, "", "/tmp/VBench cache with spaces"])
def test_setup_cache_respects_override_and_preserves_default(cache, tmp_path):
    # Execute only the variable prelude, before environment activation, installs
    # or downloads. A real script preserves BASH_SOURCE path semantics.
    prelude = SETUP.read_text().split('\ncd "$ROOT"', 1)[0]
    probe = tmp_path / "setup-probe.sh"
    probe.write_text(prelude + '\nprintf "%s\\n" "$CACHE"\n')
    env = dict(os.environ)
    env.pop("VBENCH_CACHE_DIR", None)
    if cache is not None:
        env["VBENCH_CACHE_DIR"] = cache
    result = subprocess.run(
        ["bash", str(probe)], env=env, text=True, capture_output=True, check=True,
    )
    expected = cache or str(tmp_path.parent / "runs/vbench/vbench_cache")
    assert result.stdout.strip() == expected


def test_setup_shell_syntax_without_running_installs_or_downloads():
    subprocess.run(["bash", "-n", str(SETUP)], check=True, capture_output=True)
