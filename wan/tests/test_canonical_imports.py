"""Canonical names are pickleable; removed compatibility entry points fail."""

from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
CANONICAL_EXPORTS = (
    ("method.models.nextgan", "GANVideoConfig"),
    ("method.models.nextgan", "GANVideoModel"),
    ("method.models.nextgan2", "NextGAN2VideoConfig"),
    ("method.models.nextgan2", "NextGAN2VideoModel"),
    ("method.models.tbsm", "TBSMVideoConfig"),
    ("method.models.tbsm", "TBSMVideoModel"),
    ("method.models.rcm", "T2VDistillConfig_rCM"),
    ("method.models.rcm", "T2VDistillModel_rCM"),
    ("method.models.rcm_causal", "T2VCausalConfig"),
    ("method.models.rcm_causal", "T2VCausalModel"),
    ("method.models.representation_base", "WanRepresentationConfig"),
    ("method.models.representation_base", "WanRepresentationModel"),
    ("method.models.representation_base", "FinalStepPrediction"),
    ("method.models.representation_base", "RolloutArtifacts"),
    ("method.training.trainer", "VideoTrainer"),
    ("method.checkpointing.distributed", "VideoCheckpointer"),
    ("method.sampling.callbacks", "VideoSampleCallback"),
    ("method.sampling.callbacks", "EarlyVideoSampleCallback"),
)
REMOVED_MODULES = (
    "nextgan",
    "nextgan.models.nextgan2",
    "rcm", "methods", "networks", "imaginaire", "third_party.rcm",
    "method._compat", "method.models.gan", "method.models.wan_video_base",
    "rcm.models.nextgan2_video", "rcm.models.tbsm_video",
    "methods.parameter_ema", "networks.representors.latent_dit", "imaginaire.config",
    "third_party.rcm.models.t2v_model_distill_rcm",
    "scripts.preflight_nextgan2", "scripts.sample_tbsm_checkpoint", "scripts.generate_tbsm_vbench",
    "scripts.convert_diffusers_wan_to_rcm",
)
REMOVED_SYMBOLS = (
    ("method.training.trainer", "ImaginaireTrainer_Distill"),
    ("method.checkpointing.distributed", "DistributedCheckpointer_Distill"),
    ("method.sampling.callbacks", "TBSMVideoSampleCallback"),
    ("method.sampling.callbacks", "EarlyTBSMVideoSampleCallback"),
    ("method.models.representation_base", "WanVideoModelBase"),
    ("method.models.tbsm", "WanVideoModelBase"),
    ("method.models.tbsm", "FinalStepPrediction"),
    ("method.models.tbsm", "RolloutArtifacts"),
    ("method.models.tbsm", "_validate_decoder_parallel_config"),
)


def _python(*args):
    return subprocess.run(
        [sys.executable, *args], cwd=ROOT, text=True, capture_output=True, check=True,
        timeout=60,
    )


def test_primary_package_import_stays_lazy_without_installing_aliases():
    _python("-c", "import sys; import method; "
            "assert 'torch' not in sys.modules; "
            "assert not any(name.startswith('method.models.') for name in sys.modules); "
            "assert not any(getattr(finder, '_nextgan_alias_finder', False) for finder in sys.meta_path)")


@pytest.mark.parametrize("module,symbol", CANONICAL_EXPORTS)
def test_canonical_exports_preserve_module_metadata_and_pickle_identity(module, symbol):
    implementation = importlib.import_module(module)
    value = getattr(implementation, symbol)
    assert implementation.__name__ == implementation.__spec__.name == module
    assert value.__module__ == module
    assert pickle.loads(pickle.dumps(value)) is value


@pytest.mark.parametrize("module", REMOVED_MODULES)
def test_removed_modules_are_not_importable(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


@pytest.mark.parametrize("module,symbol", REMOVED_SYMBOLS)
def test_removed_symbols_have_no_export_or_pickle_alias(module, symbol):
    implementation = importlib.import_module(module)
    assert not hasattr(implementation, symbol)
    with pytest.raises(AttributeError):
        pickle.loads(("c" + module + "\n" + symbol + "\n.").encode())


@pytest.mark.parametrize("module,symbol", [
    ("rcm.models.nextgan2_video", "NextGAN2VideoModel"),
    ("third_party.rcm.models.t2v_model_distill_rcm", "T2VDistillModel_rCM"),
    ("methods.parameter_ema", "TrainableParameterEMA"),
    ("networks.representors.latent_dit", "LatentDiTRepresentor"),
    ("imaginaire.config", "Config"),
    ("method.models.gan", "GANVideoModel"),
    ("method.models.wan_video_base", "WanVideoModelBase"),
])
def test_pickles_using_removed_module_paths_are_rejected(module, symbol):
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(("c" + module + "\n" + symbol + "\n.").encode())


def test_canonical_lazy_config_resources_reload_and_callable_export():
    _python("-c", """import importlib
from importlib.resources import files
import pkgutil
package = importlib.import_module('third_party.imaginaire.lazy_config')
module = importlib.import_module('third_party.imaginaire.lazy_config.instantiate')
from third_party.imaginaire.lazy_config import instantiate
assert callable(instantiate) and instantiate is module.instantiate
assert instantiate({'_target_': 'builtins.dict', 'value': 7}) == {'value': 7}
assert pkgutil.get_data(package.__name__, 'lazy.py') == files(package).joinpath('lazy.py').read_bytes()
assert importlib.reload(package) is package
namespace = {}
exec('from third_party.imaginaire.lazy_config import *', namespace)
assert namespace['instantiate'] is instantiate
assert namespace['LazyDict'] is package.LazyDict
""")


@pytest.mark.parametrize("recipe", [
    "builders.logistic", "builders.tbsm", "builders.nextgan2",
    "experiments.nextgan.wan21_1p3b_latent_dit",
    "experiments.nextgan2.wan21_14b",
])
def test_current_frozen_configs_pickle_with_canonical_runtime_types(recipe):
    from method.checkpointing.distributed import VideoCheckpointer
    from method.sampling.callbacks import VideoSampleCallback
    from method.training.trainer import VideoTrainer

    cfg = importlib.import_module("method.configs." + recipe).make_config()
    cfg.freeze()
    restored = pickle.loads(pickle.dumps(cfg))
    assert restored == cfg
    assert restored.trainer.type._target_ is VideoTrainer
    assert restored.checkpoint.type._target_ is VideoCheckpointer
    assert restored.trainer.callbacks.qualitative_sample._target_ is VideoSampleCallback
    assert getattr(restored, "_is_frozen", False)


def test_canonical_string_model_target_passes_preflight():
    from method.configs.builders.nextgan2 import make_config
    from scripts.preflight import verify_training_recipe

    cfg = make_config()
    cfg.model._target_ = "method.models.nextgan2.NextGAN2VideoModel"
    verify_training_recipe(cfg)


@pytest.mark.parametrize("entry", ["preflight", "sample_checkpoint", "generate_vbench", "convert_diffusers_wan"])
def test_canonical_script_entrypoints_execute_help(entry):
    assert "usage:" in _python("-m", "scripts." + entry, "--help").stdout


@pytest.mark.parametrize("entry", [
    "preflight_nextgan2", "sample_tbsm_checkpoint", "generate_tbsm_vbench",
    "convert_diffusers_wan_to_rcm",
])
@pytest.mark.parametrize("direct", [False, True])
def test_removed_script_entrypoints_fail(entry, direct):
    path = ROOT / "scripts" / f"{entry}.py"
    assert not path.exists()
    command = [str(path)] if direct else ["-m", "scripts." + entry]
    result = subprocess.run(
        [sys.executable, *command, "--help"], cwd=ROOT, text=True,
        capture_output=True, timeout=60,
    )
    assert result.returncode != 0
    assert "usage:" not in result.stdout


def test_vbench_driver_initializes_shape_before_sampling(monkeypatch, tmp_path):
    from method.configs.builders.nextgan2 import make_config
    from scripts import generate_vbench as sampler

    monkeypatch.setattr(sys, "argv", [
        "generate_vbench", "--checkpoint", str(tmp_path / "checkpoint"),
        "--output-dir", str(tmp_path / "videos"), "--group-index", "0", "--group-count", "1",
        "--num-samples", "1", "--steps", "1",
    ])
    args = sampler.parse_args()
    cfg = make_config()
    rows = [{"prompt": "test", "augmented_prompt": "test", "dimensions": ["color"]}]
    monkeypatch.setattr(sampler, "prepare_config", lambda args: (cfg, "test-config"))
    monkeypatch.setattr(sampler, "verify_training_recipe", lambda *args, **kwargs: None)
    monkeypatch.setattr(sampler, "_initialize_parallel", lambda *args: None)
    monkeypatch.setattr(sampler, "_load_rows", lambda *args: rows)
    monkeypatch.setattr(sampler, "_load_text_encoder", lambda *args: (None, None))
    monkeypatch.setattr(sampler, "_encode_prompt", lambda *args: torch.zeros(1, 1, 1))
    monkeypatch.setattr(sampler.dist, "get_rank", lambda: 0)
    for name in ("broadcast", "barrier", "destroy_process_group"):
        monkeypatch.setattr(sampler.dist, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(sampler.parallel_state, "destroy_model_parallel", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda *args, **kwargs: nullcontext())
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *args, **kwargs: tensor(*args, **{k: v for k, v in kwargs.items() if k != "device"}))
    condition = SimpleNamespace(edit_data_type=lambda value: condition)
    observed = []
    model = SimpleNamespace(
        eval=lambda: model, on_train_start=lambda: None,
        tensor_kwargs={"device": "cpu", "dtype": torch.float32},
        _get_condition_uncondition=lambda batch: (condition, condition),
        sync=lambda *args: args,
    )
    def generate(condition, uncondition, shape, **kwargs):
        observed.append(tuple(shape))
        return torch.zeros(shape), None
    model.backward_simulation = generate
    monkeypatch.setattr(sampler, "instantiate", lambda value, *args, **kwargs: model if value is cfg.model else SimpleNamespace(load=lambda model: None))
    monkeypatch.setattr(sampler, "_decode_sampling_latents", lambda *args: torch.zeros(1, 3, 81, 2, 2))
    monkeypatch.setattr(sampler, "save_image_or_video", lambda video, name, **kwargs: Path(name).write_bytes(b"cpu-driver-output"))
    sampler.main()
    assert observed == [(1, 16, 21, 60, 104)]
    manifest = json.loads((args.output_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["sampler"] == "wan_backward_simulation"
