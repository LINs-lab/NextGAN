"""Release recipes: full81, shared Gaussian, feature targets and isolated config state."""

import ast
import copy
import importlib
from pathlib import Path

import pytest
import torch

from method.configs.builders.nextgan2 import make_config
from method.data.full81 import require_full81, create_full81_dataloader


@pytest.mark.parametrize("size,dim,cp,accum", [("1p3b", 1536, 4, 2), ("14b", 5120, 8, 4)])
def test_shared_recipe_geometry_and_global_batch(size, dim, cp, accum):
    cfg = importlib.import_module(f"method.configs.experiments.nextgan2.wan21_{size}").make_config()
    model = cfg.model.config
    assert cfg.dataloader_train._target_ is cfg.dataloader_val._target_ is create_full81_dataloader
    assert model.net.dim == dim and "enable_v_head" not in model.net
    assert "pair_feature_noise" not in model and model.tokenizer.chunk_duration == 81
    assert cfg.model_parallel.context_parallel_size == model.fsdp_shard_size == cp
    assert cfg.trainer.grad_accum_iter == accum
    assert 32 // cp * accum * cfg.dataloader_train.batch_size == 16
    assert cfg.trainer.max_iter == 8000 and cfg.trainer.seed == 42
    assert cfg.optimizer.lr == 1e-5 and model.tracker_lr == 5e-5
    assert model.lora.rank == model.lora.alpha == 256
    assert tuple(model.latent_feature_spatial_pool) == ((1, 1) if size == "1p3b" else (2, 2))
    assert cfg.checkpoint.strict_resume and cfg.checkpoint.load_training_state
    assert cfg.checkpoint.load_path == "" and cfg.checkpoint.keys_not_to_resume == []
    rep = model.matchers[0]["representor"]
    assert [tuple(f["representor"]["layers"]) for f in model.matchers] == [(7,), (11,), (15,)]
    assert not {"noise_timestep_range", "noise_flow_shift"}.intersection(rep)


def test_builder_does_not_share_mutable_config_across_methods_or_model_sizes():
    first = make_config()
    frozen = copy.deepcopy(first)
    another = make_config()
    another.model.config.matchers[0]["params"]["ema_beta"] = .5
    make_config(size="14b")
    assert first == frozen == make_config()
    assert first.model.config.matchers[0]["params"]["ema_beta"] == .999
    assert len(first.model.config.matchers) == 3
    assert set(first.model.config.matchers[0]["params"]) == {"ema_beta", "tracker_init_seed"}
    assert "use_potential_grad" not in first.model.config.matchers[0]["tracker"]
    assert "clean_timestep" not in first.model.config.matchers[0]["representor"]


@pytest.mark.parametrize("kwargs", [
    dict(noise_range=(0, 500)), dict(noise_shift=5),
])
def test_builder_rejects_retired_noise_ablation_options(kwargs):
    with pytest.raises(TypeError):
        make_config(**kwargs)


@pytest.mark.parametrize("variant", ["raw_features", "split_feature", "direct_latent", "joint_latent"])
def test_builder_has_no_variant_switch(variant):
    with pytest.raises(TypeError, match="variant"):
        make_config(variant=variant)


def test_full81_validator_returns_identical_data_and_rejects_prefixes():
    full = {"latents": torch.empty(16, 21, 60, 104), "prompt": "identity"}
    assert require_full81(full) is full
    for shape in [(16, 9, 60, 104), (16, 21, 32, 56), (1, 16, 21, 60, 104)]:
        with pytest.raises(ValueError, match="Full81"):
            require_full81({"latents": torch.empty(shape)})
    with pytest.raises(ValueError, match="must not be replaced"):
        create_full81_dataloader(sample_transform=lambda value: value)


def test_preflight_rejects_disabling_shared_noise_or_reopening_clean_and_latent_inputs():
    from scripts.preflight import verify_config
    cfg = make_config()
    assert verify_config(cfg)["query_space"] == verify_config(cfg)["target_space"] == "feature"
    from omegaconf import OmegaConf
    OmegaConf.update(cfg.model.config, "pair_feature_noise", False, force_add=True)
    with pytest.raises(ValueError, match="Unsupported.*pair_feature_noise"):
        verify_config(cfg)
    cfg = make_config()
    cfg.model.config.matchers[0]["representor"]["noise_timestep_range"] = None
    with pytest.raises(ValueError, match="Unsupported.*noise_timestep_range"):
        verify_config(cfg)
    cfg = make_config()
    cfg.model.config.matchers[0]["representor"]["type"] = "raw_latent"
    with pytest.raises(ValueError, match="input space"):
        verify_config(cfg)


@pytest.mark.parametrize("key,value", [
    ("model.config.matchers.0.representor.layers", [13]),
    ("model.config.latent_feature_spatial_pool", [2, 2]),
    ("model.config.matchers.0.params.normalize_v", False),
    ("model.config.matchers.0.tracker.use_potential_grad", False),
    ("model.config.matchers.0.representor.noise_timestep_range", [0, 500]),
    ("model.config.matchers.0.representor.noise_flow_shift", 5),
])
def test_preflight_locks_three_fields_and_rejects_reintroduced_ablations(key, value):
    from omegaconf import OmegaConf
    from scripts.preflight import verify_config
    cfg = make_config()
    OmegaConf.update(cfg.model.config, key.removeprefix("model.config."), value, force_add=True)
    with pytest.raises(ValueError):
        verify_config(cfg)


@pytest.mark.parametrize("override_arg", [
    "model.config.pair_feature_noise=False",
    "+model.config.matchers.0.representor.noise_timestep_range=null",
    "model.config.matchers.0.representor.type=raw_latent",
])
def test_training_entry_rejects_out_of_scope_cli_overrides_before_distributed_init(override_arg, monkeypatch):
    from types import SimpleNamespace
    from third_party.imaginaire.utils.config_helper import override
    from scripts import train
    if "pair_feature_noise" in override_arg:
        from omegaconf import OmegaConf
        cfg = make_config()
        OmegaConf.update(cfg.model.config, "pair_feature_noise", False, force_add=True)
    else:
        cfg = override(make_config(), ["--", override_arg])
    def unexpected_init():
        raise AssertionError("distributed init must not run for a rejected recipe")
    monkeypatch.setattr(train.distributed, "init", unexpected_init)
    with pytest.raises(ValueError):
        train.launch(cfg, SimpleNamespace())


def test_training_scope_check_leaves_other_methods_unchanged():
    from scripts.preflight import verify_training_recipe
    from method.configs.builders.tbsm import make_config as make_tbsm_config
    cfg = make_tbsm_config()
    before = copy.deepcopy(cfg)
    verify_training_recipe(cfg)
    assert cfg == before


@pytest.mark.parametrize("key,value", [
    ("direct_latent_raw_coordinates", False),
    ("tracker_actual_noise_time", False),
    ("tracker_pretrained_dit", False),
    ("matchers.0.normalize_v", False),
    ("matchers.0.representor.normalize_v", False),
    ("matchers.0.tracker.normalize_v", False),
    ("matchers.0.tracker.feat_dim", 1536),
    ("matchers.0.tracker.compute_dtype", "bf16"),
    ("matchers.0.representor.feat_dim", 5120),
])
def test_forced_legacy_or_invalid_fields_fail_before_training_initialization(key, value, monkeypatch):
    from omegaconf import OmegaConf
    from types import SimpleNamespace
    from scripts import train
    cfg = make_config()
    OmegaConf.update(cfg.model.config, key, value, force_add=True)
    monkeypatch.setenv("WORLD_SIZE", "32")
    def unexpected_init():
        raise AssertionError("invalid options reached distributed initialization")
    monkeypatch.setattr(train.distributed, "init", unexpected_init)
    with pytest.raises(ValueError):
        train.launch(cfg, SimpleNamespace())


RETIRED_TARGETS = [
    "method.models.nextgan2_raw_feature_video.NextGAN2RawFeatureVideoModel",
    "method.models.nextgan2_split_feature_video.NextGAN2SplitFeatureVideoModel",
    "method.models.nextgan2_direct_latent_video.NextGAN2DirectLatentVideoModel",
]


@pytest.mark.parametrize("target", RETIRED_TARGETS)
def test_retired_model_target_fails_before_training_initialization(target, monkeypatch):
    from types import SimpleNamespace
    from scripts import train
    cfg = make_config()
    cfg.model._target_ = target
    monkeypatch.setenv("WORLD_SIZE", "32")
    def unexpected_init():
        raise AssertionError("retired model target reached distributed initialization")
    monkeypatch.setattr(train.distributed, "init", unexpected_init)
    with pytest.raises(ValueError, match="Retired NextGAN2 model target"):
        train.launch(cfg, SimpleNamespace())


@pytest.mark.parametrize("size,cp,shard,world", [
    ("1p3b", 8, 4, 32), ("14b", 3, 8, 24), ("1p3b", 4, 6, 32),
    ("14b", 8, 8, 4), ("14b", 8, 8, 0),
])
def test_preflight_rejects_incompatible_parallel_layout(size, cp, shard, world):
    from scripts.preflight import verify_config, verify_parallel_layout
    cfg = make_config(size=size)
    cfg.model_parallel.context_parallel_size = cp
    cfg.model.config.fsdp_shard_size = shard
    with pytest.raises(ValueError):
        verify_config(cfg)
        verify_parallel_layout(cfg, world_size=world)


def test_training_rejects_world_size_before_distributed_init(monkeypatch):
    from types import SimpleNamespace
    from scripts import train
    monkeypatch.setenv("WORLD_SIZE", "2")
    def unexpected_init():
        raise AssertionError("invalid layout reached distributed initialization")
    monkeypatch.setattr(train.distributed, "init", unexpected_init)
    with pytest.raises(ValueError, match="Total GPUs"):
        train.launch(make_config(), SimpleNamespace())


def test_public_config_import_graph_has_no_historical_recipe_dependency():
    root = Path(__file__).resolve().parents[1]
    experiment_root = root / "method/configs/experiments/nextgan2"
    public_names = {
        "wan21_1p3b", "wan21_14b",
        "wan21_1p3b_internvideo_next_dinov3",
        "wan21_1p3b_dinov3_vjepa2_videomaev2",
    }
    assert {p.stem for p in experiment_root.glob("wan21_*.py")} == public_names
    allowed = {"method.configs.pretrained_paths", "method.configs.defaults",
               "method.configs.builders.nextgan2", "method.configs.builders.common",
               "method.configs.builders.representors"}
    allowed.update("method.configs.experiments.nextgan2." + name for name in public_names)
    package_names = {"method.configs.builders", "method.configs.experiments",
                     "method.configs.experiments.nextgan2"}
    pending = list(allowed) + ["scripts.train", "scripts.preflight",
                               "scripts.sample_checkpoint", "scripts.generate_vbench"]
    visited = set()
    retired_modules = {
        "method.objectives.frozen_gain_sn", "method.objectives.nextgan2_raw_feature", "method.objectives.nextgan2_split_feature",
        "method.objectives.wan_feature_tracker", "method.objectives.wan_split_feature_tracker",
        "method.representations.raw_latent", "method.models.nextgan2_raw_feature_video",
        "method.models.nextgan2_split_feature_video",
    }

    def source(module):
        path = root.joinpath(*module.split("."))
        for candidate in (path.with_suffix(".py"), path / "__init__.py"):
            if candidate.is_file():
                return candidate

    while pending:
        module = pending.pop()
        if module in visited:
            continue
        visited.add(module)
        path = source(module)
        if path is None:
            continue
        assert "configs/eagent" not in path.as_posix()
        parent = module if path.name == "__init__.py" else module.rpartition(".")[0]
        imported = set()
        # Include package initializers, which Python executes before children.
        parts = module.split(".")
        imported.update(".".join(parts[:i]) for i in range(1, len(parts)))
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                name = node.module or ""
                if node.level:
                    name = importlib.util.resolve_name("." * node.level + name, parent)
                imported.add(name)
                imported.update(name + "." + alias.name for alias in node.names if alias.name != "*")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                # Check CLI recipe defaults as well as ordinary import edges.
                imported.update(kw.value.value for kw in node.keywords if kw.arg == "default"
                                and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
                                and kw.value.value.startswith("method.configs."))
        for name in imported:
            assert not any(name == old or name.startswith(old + ".") for old in retired_modules), (path, name)
            if name.startswith("method.configs."):
                assert (name in allowed or name in package_names or name.startswith("method.configs.defaults.")
                        or any(name.startswith(prefix + ".") for prefix in allowed)), (path, name)
            if source(name):
                pending.append(name)
