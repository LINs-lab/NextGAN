"""The F81 release surface must be independent of retired experiment recipes."""

import ast
import copy
import importlib
from pathlib import Path
import pickle

import pytest

from third_party.imaginaire.config import CheckpointConfig, TrainerConfig
from scripts.preflight import verify_training_recipe


BUILDERS = (
    "builders.logistic", "builders.logistic_streaming", "builders.nextgan_video",
    "builders.nextgan_latent", "builders.nextgan2", "builders.tbsm",
)
PUBLIC_VARIANTS = {
    "nextgan2": ("",),
    "nextgan": ("latent_dit", "dinov3_vjepa2_videomaev2"),
    "logistic": ("latent_dit", "internvideo_next_dinov3", "dinov3_vjepa2_videomaev2"),
    "tbsm": ("videomae", "latent_dit"),
}
COMBINATIONS = {
    "internvideo_next_dinov3": ["internvideo_next", "dinov3"],
    "dinov3_vjepa2_videomaev2": ["dinov3", "vjepa2", "videomae_v2"],
}
PUBLIC_CASES = [
    (method, size, variant)
    for method, variants in PUBLIC_VARIANTS.items()
    for size in ("1p3b", "14b")
    for variant in variants
] + [
    ("nextgan2", "1p3b", combination) for combination in COMBINATIONS
] + [
    ("nextgan", "1p3b", "internvideo_next_dinov3"),
] + [
    ("tbsm", "1p3b", combination) for combination in COMBINATIONS
]
RETIRED_EXPERIMENT_MODULES = (
    "experiments.logistic.wan21_1p3b_dinov3",
    "experiments.logistic.wan21_1p3b_internvideo_next",
    "experiments.logistic.wan21_1p3b_videomaev2",
    "experiments.logistic.wan21_1p3b_vjepa2",
    "experiments.logistic.wan21_14b_videomae",
    "experiments.tbsm.wan21_1p3b_projectile",
    "experiments.tbsm.wan21_14b_projectile",
    "experiments.tbsm.wan21_1p3b_projectile_internvideo_next_dinov3",
    "experiments.tbsm.wan21_1p3b_projectile_dinov3_vjepa2_videomaev2",
)
RETIRED_CONFIG_NAMES = (
    "nextgan2_base", "nextgan_video_base", "nextgan_latent_base",
    "gan_wan21_1p3b_logistic", "gan_wan21_1p3b_logistic_f81_250k_2n16g_streaming",
    "tbsm_wan21_1p3b", "nextgan2_wan21_1p3b_f81_shared_noise",
    "nextgan2_wan21_14b_f81_shared_noise",
    "nextgan_f81_4n32g_layer11_d2_pool2x2_g1e5_d5e5_gb16",
    "nextgan_wan21_1p3b_f81_3n24g_cp8_fsdp8_three_representers",
    "gan_wan21_14b_logistic_2n16g",
    "gan_wan21_14b_logistic_4n32g_internvideo_next_dinov3",
    "gan_wan21_1p3b_logistic_f81_250k_2n16g_dinov3",
    "gan_wan21_1p3b_logistic_f81_250k_2n16g_internvideo_next_streaming",
    "gan_wan21_1p3b_logistic_f81_250k_2n16g_videomaev2_streaming",
    "gan_wan21_1p3b_logistic_f81_250k_2n16g_vjepa2",
    "gan_wan21_1p3b_logistic_f81_250k_4n32g_internvideo_next_dinov3_streaming",
    "gan_wan21_1p3b_logistic_f81_4n32g_noisy_latent_dit",
    "tbsm_wan21_1p3b_f81_250k_4n32g", "tbsm_wan21_1p3b_f81_latent_dit",
    "tbsm_projectile_query_wan21_1p3b_f81_256p",
)


def public_modules():
    root = Path(__file__).resolve().parents[1] / "method/configs"
    return sorted(
        ".".join(p.relative_to(root).with_suffix("").parts)
        for method in ("nextgan", "nextgan2", "logistic", "tbsm")
        for p in (root / "experiments" / method).glob("wan21_*.py")
    )


def active_modules():
    return sorted([*BUILDERS, *public_modules()])


def test_release_index_distinguishes_twenty_one_experiments_from_six_builders():
    from collections import Counter

    experiments = public_modules()
    assert len(experiments) == 21
    assert Counter(name.split(".")[1] for name in experiments) == {
        "nextgan": 5, "nextgan2": 4, "logistic": 6, "tbsm": 6,
    }
    assert experiments == sorted(
        f"experiments.{method}.wan21_{size}" + (f"_{variant}" if variant else "")
        for method, size, variant in PUBLIC_CASES
    )
    root = Path(__file__).resolve().parents[1] / "method/configs/builders"
    callable_builders = {
        "builders." + path.stem
        for path in root.glob("*.py")
        if any(isinstance(node, ast.FunctionDef) and node.name == "make_config"
               for node in ast.parse(path.read_text()).body)
    }
    assert callable_builders == set(BUILDERS)
    assert not set(experiments) & callable_builders


@pytest.mark.parametrize("method", ["nextgan2", "nextgan", "logistic", "tbsm"])
@pytest.mark.parametrize("size", ["1p3b", "14b"])
def test_every_method_has_a_public_latent_dit_route_at_each_scale(method, size):
    suffix = "" if method == "nextgan2" else "_latent_dit"
    module = f"experiments.{method}.wan21_{size}{suffix}"
    assert module in public_modules()
    cfg = importlib.import_module("method.configs." + module).make_config()
    fields = cfg.model.config.get("discriminators", cfg.model.config.get("matchers"))
    assert fields and all(field["representor"]["type"] == "latent_dit" for field in fields)


@pytest.mark.parametrize("method,size,variant", PUBLIC_CASES)
def test_public_variant_matches_backbone_weights_and_representation_width(size, method, variant):
    from method.configs.pretrained_paths import WAN_1P3B_BASE_DCP, WAN_14B_BASE_DCP

    name = f"experiments.{method}.wan21_{size}" + (f"_{variant}" if variant else "")
    cfg = importlib.import_module("method.configs." + name).make_config()
    model = cfg.model.config
    assert cfg.trainer.max_iter == 8000
    dim, ffn, heads, layers, weights = (
        (1536, 8960, 12, 30, WAN_1P3B_BASE_DCP)
        if size == "1p3b" else (5120, 13824, 40, 40, WAN_14B_BASE_DCP)
    )
    assert (model.net.dim, model.net.ffn_dim, model.net.num_heads, model.net.num_layers) == (
        dim, ffn, heads, layers,
    )
    assert model.pretrained_dcp == str(weights)
    fields = model.get("discriminators", model.get("matchers"))
    representations = [field["representor"] for field in fields]
    assert all(not {"noise_timestep_range", "noise_flow_shift"}.intersection(rep)
               for rep in representations)
    expected = {**COMBINATIONS, "videomae": ["videomae"]}.get(
        variant
    )
    if expected is not None:
        assert [rep["type"] for rep in representations] == expected
    else:
        assert all(rep["type"] == "latent_dit" and rep["feat_dim"] == dim
                   for rep in representations)
        expected_layers = [(7,), (11,), (15,)]
        assert [tuple(rep["layers"]) for rep in representations] == expected_layers
        assert tuple(model.latent_feature_spatial_pool) == ((1, 1) if size == "1p3b" else (2, 2))
    if method in {"nextgan", "logistic"}:
        assert model.loss_mode == method
    if method == "nextgan2":
        for index, field in enumerate(fields):
            assert field["tracker"]["compute_dtype"] == "fp32"
            assert "use_potential_grad" not in field["tracker"]
            assert dict(field["params"]) == {
                "ema_beta": 0.999, "tracker_init_seed": 42000 + index,
            }
    verify_training_recipe(cfg)


@pytest.mark.parametrize("method", ["nextgan2", "nextgan", "logistic", "tbsm"])
@pytest.mark.parametrize("combination", COMBINATIONS)
def test_every_1p3b_method_has_both_clean_video_combinations(method, combination):
    name = f"experiments.{method}.wan21_1p3b_{combination}"
    assert name in public_modules()
    cfg = importlib.import_module("method.configs." + name).make_config()
    fields = cfg.model.config.get("discriminators", cfg.model.config.get("matchers"))
    assert [field["representor"]["type"] for field in fields] == COMBINATIONS[combination]
    for field in fields:
        assert set(field) == {"representor", "tracker", "params"}
        assert not {"noise_timestep_range", "noise_flow_shift", "clean_timestep"}.intersection(
            field["representor"]
        )
    verify_training_recipe(cfg)


@pytest.mark.parametrize("name", RETIRED_EXPERIMENT_MODULES)
def test_removed_experiment_modules_have_no_alias(name):
    root = Path(__file__).resolve().parents[1]
    module = "method.configs." + name
    assert not root.joinpath(*module.split(".")).with_suffix(".py").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(("c" + module + "\nmake_config\n.").encode())


def test_old_flat_config_names_have_no_module_path_or_pickle_alias():
    from third_party.imaginaire.utils.config_helper import get_config_module

    root = Path(__file__).resolve().parents[1]
    assert len(RETIRED_CONFIG_NAMES) == 21
    for name in RETIRED_CONFIG_NAMES:
        assert not (root / "method/configs" / f"{name}.py").exists()
        for prefix in ("method.configs", "rcm.configs", "third_party.rcm.configs"):
            module = prefix + "." + name
            with pytest.raises(ModuleNotFoundError):
                importlib.import_module(module)
            with pytest.raises(ModuleNotFoundError):
                pickle.loads(("c" + module + "\nmake_config\n.").encode())
            with pytest.raises(AssertionError, match="not found"):
                get_config_module(module.replace(".", "/") + ".py")


def test_current_video_recipes_use_f81_without_campaign_environment(monkeypatch):
    for key in (
        "TBSM_VARIATIONAL_PARENT_CHECKPOINT",
        "TBSM_VARIATIONAL_SESSION_ROOT",
        "NEXTGAN_BENCH_CHUNK",
        "NEXTGAN_BENCH_CHECKPOINT",
    ):
        monkeypatch.delenv(key, raising=False)
    names = active_modules()
    assert len(names) == 27
    for name in names:
        assert not any(
            word in name
            for word in ("f17", "f33", "smoke", "bench", "trial", "resume", "from_f33")
        )
        cfg = importlib.import_module("method.configs." + name).make_config()
        verify_training_recipe(cfg)
        assert cfg.trainer.max_iter == 8000
        assert cfg.model.config.tokenizer.chunk_duration == 81
        for loader in (cfg.dataloader_train, cfg.dataloader_val):
            assert loader.get("latent_frames", 21) == 21


@pytest.mark.parametrize(
    "name",
    [
        "experiments.nextgan.wan21_1p3b_latent_dit",
        "experiments.tbsm.wan21_1p3b_latent_dit",
    ],
)
def test_building_another_recipe_does_not_mutate_optimizer(name):
    recipe = importlib.import_module("method.configs." + name)
    first = recipe.make_config()
    expected = copy.deepcopy(first.optimizer)
    importlib.import_module("method.configs.experiments.logistic.wan21_14b_internvideo_next_dinov3").make_config()
    second = recipe.make_config()
    assert first.optimizer == expected
    assert first.optimizer is not second.optimizer
    second.optimizer.lr *= 2
    assert first.optimizer == expected


def test_default_checkpoint_and_trainer_containers_are_independent():
    first_checkpoint, second_checkpoint = CheckpointConfig(), CheckpointConfig()
    first_checkpoint.keys_not_to_resume.append("model")
    assert second_checkpoint.keys_not_to_resume == []
    assert CheckpointConfig().keys_not_to_resume == []

    first_trainer, second_trainer = TrainerConfig(), TrainerConfig()
    first_trainer.callbacks.pop("ema")
    first_trainer.callbacks.progress_bar["probe"] = True
    assert "ema" in second_trainer.callbacks
    assert "probe" not in second_trainer.callbacks.progress_bar
    assert second_trainer.callbacks == TrainerConfig().callbacks


@pytest.mark.parametrize(
    "name",
    ["builders.tbsm", "builders.logistic", "builders.nextgan2"],
)
def test_recipe_recovery_and_callbacks_are_isolated_between_builds(name):
    recipe = importlib.import_module("method.configs." + name)
    first = recipe.make_config()
    first.checkpoint.keys_not_to_resume.append("model")
    first.trainer.callbacks.pop("iteration_logger")
    second = recipe.make_config()
    assert second.checkpoint.keys_not_to_resume == []
    assert "iteration_logger" in second.trainer.callbacks


def test_logistic_builder_keeps_default_name_and_accepts_custom_name():
    recipe = importlib.import_module("method.configs.builders.logistic")
    assert recipe.make_config().job.name == "wan21_1p3b_logistic-adversarial"
    custom = recipe.make_config(job_name="isolated-run")
    assert custom.job.name == "isolated-run"
    assert custom.job.path.endswith("/isolated-run")
    assert recipe.make_config().job.name == "wan21_1p3b_logistic-adversarial"


@pytest.mark.parametrize("name,subdir", [
    ("builders.logistic", "gan_samples"),
    ("builders.logistic_streaming", "gan_samples"),
    ("builders.nextgan_video", "gan_samples"),
    ("builders.nextgan_latent", "gan_samples"),
    ("builders.tbsm", "tbsm_samples"),
    ("builders.nextgan2", "nextgan2_samples"),
])
def test_method_builders_keep_their_existing_sampling_output_directory(name, subdir):
    cfg = importlib.import_module("method.configs." + name).make_config()
    assert cfg.trainer.callbacks.qualitative_sample.output_subdir == subdir


def test_active_config_imports_resolve_without_archive_or_removed_modules():
    root = Path(__file__).resolve().parents[1]
    pending = [
        ("method.configs." + name, root.joinpath("method", "configs", *name.split(".")).with_suffix(".py"))
        for name in active_modules()
    ]
    seen = set()
    while pending:
        module, path = pending.pop()
        if module in seen:
            continue
        seen.add(module)
        assert "/archive/" not in str(path) and "/configs/eagent/" not in str(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.ImportFrom) or not node.module or node.level:
                continue
            name = node.module
            if not name.startswith("method.configs."):
                continue
            target = root.joinpath(*name.split("."))
            target = target.with_suffix(".py") if target.with_suffix(".py").is_file() else target / "__init__.py"
            assert target.is_file(), (path, name)
            pending.append((name, target))
