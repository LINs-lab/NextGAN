"""Canonical methods share a neutral Wan base without compatibility packages."""

import ast
import importlib
from pathlib import Path
import pickle
import pickletools
import subprocess
import sys

import pytest


def test_primary_package_does_not_import_legacy_or_native_rcm_modules():
    root = Path(__file__).resolve().parents[1] / "method"
    forbidden = ("nextgan", "rcm", "methods", "networks", "imaginaire", "third_party.rcm", "method._compat")
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert not any(
                    name == prefix or name.startswith(prefix + ".")
                    for prefix in forbidden
                ), (path, name)


def test_wan_base_is_shared_and_does_not_choose_a_training_objective():
    from method.models.nextgan import GANVideoModel
    from method.models.nextgan2 import NextGAN2VideoModel
    from method.models.tbsm import TBSMVideoModel
    from method.models.rcm import T2VDistillModel_rCM
    from method.models.rcm_causal import T2VCausalModel
    from method.models.representation_base import WanRepresentationModel
    from method.models.wan_base import WanBase

    for model in (GANVideoModel, NextGAN2VideoModel, TBSMVideoModel, T2VDistillModel_rCM, T2VCausalModel):
        assert issubclass(model, WanBase)
    for model in (T2VDistillModel_rCM, T2VCausalModel):
        assert not issubclass(model, WanRepresentationModel)
    assert not issubclass(NextGAN2VideoModel, TBSMVideoModel)
    source = Path(__file__).resolve().parents[1] / "method/models/wan_base.py"
    tree = ast.parse(source.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("method.objectives", "method.models.tbsm", "method.models.rcm"))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            assert node.attr not in {"net_teacher", "net_fake_score", "representation_fields", "optimizer_dict", "generator_ema"}


def test_nextgan2_has_no_tbsm_method_dependency():
    from method.models.nextgan2 import NextGAN2VideoConfig, NextGAN2VideoModel
    from method.models.representation_base import WanRepresentationConfig, WanRepresentationModel
    from method.models.tbsm import TBSMVideoConfig, TBSMVideoModel
    from method.objectives.nextgan2 import NextGAN2Scattering
    from method.objectives.tbsm import RepresentationScattering
    from method.objectives.representation_factory import TrackedRepresentation

    assert issubclass(NextGAN2VideoConfig, WanRepresentationConfig)
    assert not issubclass(NextGAN2VideoConfig, TBSMVideoConfig)
    assert issubclass(NextGAN2VideoModel, WanRepresentationModel)
    assert not issubclass(NextGAN2VideoModel, TBSMVideoModel)
    assert issubclass(NextGAN2Scattering, TrackedRepresentation)
    assert not issubclass(NextGAN2Scattering, RepresentationScattering)
    root = Path(__file__).resolve().parents[1]
    for path in (root / "method/models/nextgan2.py", root / "method/objectives/nextgan2.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module not in {"method.models.tbsm", "method.objectives.tbsm"}


def test_method_is_the_only_local_package_root_and_old_pickles_have_no_alias():
    root = Path(__file__).resolve().parents[1]
    source = """
import importlib
from pathlib import Path
import pickle
import sys
import method

assert Path(method.__file__).resolve() == Path.cwd() / "method/__init__.py"
assert "torch" not in sys.modules
for module in ("nextgan", "nextgan.models.nextgan2", "nextgan.configs.builders.nextgan2"):
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as exc:
        assert exc.name == "nextgan", exc
    else:
        raise AssertionError("Removed package root unexpectedly imported: " + module)
try:
    pickle.loads(b"cnextgan.models.nextgan2\\nNextGAN2VideoModel\\n.")
except ModuleNotFoundError as exc:
    assert exc.name == "nextgan", exc
else:
    raise AssertionError("Removed package root unexpectedly restored an old pickle")
"""
    result = subprocess.run(
        [sys.executable, "-c", source], cwd=root, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("module,symbol", [
    ("method.models.nextgan", "GANVideoModel"),
    ("method.models.nextgan2", "NextGAN2VideoModel"),
    ("method.models.tbsm", "TBSMVideoModel"),
    ("method.models.rcm", "T2VDistillModel_rCM"),
    ("method.models.rcm_causal", "T2VCausalModel"),
])
def test_current_model_class_pickles_use_the_method_package(module, symbol):
    value = getattr(importlib.import_module(module), symbol)
    assert value.__module__ == module
    assert pickle.loads(pickle.dumps(value, protocol=4)) is value


def test_frozen_current_configuration_contains_no_removed_package_globals():
    from method.configs.experiments.nextgan2.wan21_1p3b import make_config
    from method.models.nextgan2 import NextGAN2VideoModel
    from scripts.preflight import verify_training_recipe

    cfg = make_config()
    cfg.freeze()
    payload = pickle.dumps(cfg, protocol=4)
    globals_or_strings = [argument for _, argument, _ in pickletools.genops(payload)
                          if isinstance(argument, str)]
    assert "method.models.nextgan2" in globals_or_strings
    assert not any(value == "nextgan" or value.startswith("nextgan.")
                   for value in globals_or_strings)
    restored = pickle.loads(payload)
    assert restored.model._target_ is NextGAN2VideoModel
    verify_training_recipe(restored)
