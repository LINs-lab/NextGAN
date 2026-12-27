"""Shared builders preserve recipe schemas and keep methods independent."""

import ast
import copy
import importlib
import inspect
from pathlib import Path

from omegaconf import OmegaConf
import pytest


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "method/configs"
COMMON = "method.configs.builders.common"
ADVERSARIAL = "method.configs.builders.adversarial"
RECIPES = (
    "experiments.nextgan.wan21_1p3b_latent_dit",
    "builders.logistic",
    "builders.tbsm",
    "builders.nextgan2",
)


def _source(module):
    path = ROOT.joinpath(*module.split("."))
    return next(
        (candidate for candidate in (path.with_suffix(".py"), path / "__init__.py")
         if candidate.is_file()),
        None,
    )


def _imports(module):
    path = _source(module)
    assert path is not None, module
    parent = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level:
                name = importlib.util.resolve_name("." * node.level + name, parent)
            yield name
            yield from (name + "." + alias.name for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.Call):
            function = node.func
            dynamic_import = (
                isinstance(function, ast.Name) and function.id == "__import__"
            ) or (
                isinstance(function, ast.Attribute) and function.attr == "import_module"
            )
            if dynamic_import and node.args and isinstance(node.args[0], ast.Constant):
                name = node.args[0].value
                if isinstance(name, str):
                    yield name


def _within(module, prefix):
    return module == prefix or module.startswith(prefix + ".")


def test_nextgan_config_graph_uses_shared_builders_without_other_method_recipes():
    entries = sorted((CONFIG_ROOT / "experiments/nextgan").glob("wan21_*.py"))
    entries += [CONFIG_ROOT / "builders/nextgan_video.py", CONFIG_ROOT / "builders/nextgan_latent.py"]
    assert entries
    pending = ["method.configs." + ".".join(path.relative_to(CONFIG_ROOT).with_suffix("").parts)
               for path in entries]
    visited = set()
    while pending:
        module = pending.pop()
        if module in visited:
            continue
        visited.add(module)
        parts = module.split(".")
        imports = set(_imports(module))
        imports.update(".".join(parts[:index]) for index in range(2, len(parts)))
        for dependency in imports:
            if not dependency.startswith("method.configs."):
                continue
            assert not dependency.startswith((
                "method.configs.gan", "method.configs.tbsm",
                "method.configs.builders.logistic", "method.configs.builders.tbsm",
                "method.configs.experiments.logistic", "method.configs.experiments.tbsm",
            )), (
                module, dependency
            )
            if _source(dependency) is not None:
                pending.append(dependency)
    assert COMMON in visited and ADVERSARIAL in visited


def test_common_builder_has_no_method_or_recipe_imports():
    for dependency in _imports(COMMON):
        assert not any(_within(dependency, prefix) for prefix in (
            "method.models", "method.objectives",
        )), dependency
        if dependency.startswith("method.configs."):
            assert any(_within(dependency, prefix) for prefix in (
                COMMON, "method.configs.defaults", "method.configs.pretrained_paths",
            )), dependency


def test_adversarial_builder_imports_only_its_model_and_shared_config_facilities():
    allowed = (
        "method.models.nextgan", COMMON, "method.configs.defaults",
        "method.configs.pretrained_paths",
    )
    for dependency in _imports(ADVERSARIAL):
        if dependency.startswith("method."):
            assert any(_within(dependency, prefix) for prefix in allowed), dependency


def _make(recipe):
    return importlib.import_module("method.configs." + recipe).make_config()


def _defaults():
    from method.backbones.wan21 import WanModel
    from method.configs.defaults.conditioner import TextConditionerNoDropConfig
    from method.configs.defaults.optimizer import AdamWConfig, FusedAdamWConfig
    from method.configs.defaults.scheduler import LambdaLinearSchedulerConfig

    return {
        "conditioner": TextConditionerNoDropConfig,
        "adamw": AdamWConfig,
        "fused_adamw": FusedAdamWConfig,
        "scheduler": LambdaLinearSchedulerConfig,
        "wan_sac": inspect.signature(WanModel).parameters["sac_config"].default,
    }


@pytest.mark.parametrize("mutated_recipe", RECIPES)
def test_interleaved_methods_do_not_share_nested_config_or_default_state(mutated_recipe):
    defaults = copy.deepcopy(_defaults())
    configs = {name: _make(name) for name in RECIPES}
    expected = copy.deepcopy(configs)
    cfg = configs[mutated_recipe]
    model = cfg.model.config
    model.conditioner.text.input_key.append("test_only_embedding")
    model.conditioner.text.dropout_rate = 0.25
    model.net.sac_config.mode = "mm_only" if model.net.sac_config.mode == "none" else "none"
    model.lora.rank += 1
    fields = model.get("discriminators", model.get("matchers"))
    fields[0]["tracker"]["hidden_dim"] += 8
    fields.append(copy.deepcopy(fields[0]))
    cfg.trainer.callbacks.qualitative_sample.every_n += 1
    cfg.checkpoint.keys_not_to_resume.append("model")
    cfg.scheduler.warm_up_steps[0] += 1
    cfg.optimizer.lr *= 2
    cfg.optimizer.betas[0] = 0.123

    # Construction order and model size must not change any existing config,
    # other method's fresh config, or imported default object.
    importlib.import_module("method.configs.builders.nextgan2").make_config(size="14b")
    for name in reversed(RECIPES):
        assert _make(name) == expected[name], name
        if name != mutated_recipe:
            assert configs[name] == expected[name], name
    assert _defaults() == defaults


def test_builder_signatures_keep_their_keyword_only_parameters():
    cases = (
        ("builders.logistic", {
            "tracker_context_parallel": False,
            "critic_steps": 2, "context_parallel_size": 2, "fsdp_shard_size": 4,
            "decoder_pipeline_stages": 1, "decoder_pipeline_temporal_chunk_size": 0,
            "decoder_pipeline_input_shape": None, "decoder_pipeline_cuts": None,
            "representor_compute_dtype": "bf16", "job_name": "wan21_1p3b_logistic-adversarial",
        }),
        ("builders.tbsm", {
            "size": "1p3b",
            "decoder_pipeline_stages": 1, "decoder_pipeline_temporal_chunk_size": 0,
            "decoder_pipeline_input_shape": None,
        }),
        ("builders.nextgan2", {"size": "1p3b"}),
        ("builders.nextgan_video", {"size": "1p3b"}),
        ("builders.nextgan_latent", {"size": "1p3b"}),
    )
    for name, defaults in cases:
        parameters = inspect.signature(
            importlib.import_module("method.configs." + name).make_config
        ).parameters
        assert list(parameters) == list(defaults), name
        for key, parameter in parameters.items():
            assert parameter.kind is inspect.Parameter.KEYWORD_ONLY, (name, key)
            assert parameter.default == defaults[key], (name, key)


@pytest.mark.parametrize("size,dim", [("1p3b", 1536), ("14b", 5120)])
def test_shared_wan_components_match_size_and_remain_independent(size, dim):
    from method.configs.builders import common
    from method.configs.pretrained_paths import WAN_1P3B_BASE_DCP, WAN_14B_BASE_DCP

    assert not hasattr(common, "make_wan21_1p3b_components")
    first = common.make_wan21_components(size=size)
    expected = copy.deepcopy(first)
    assert first["net"].dim == dim
    assert first["pretrained_dcp"] == str(
        WAN_1P3B_BASE_DCP if size == "1p3b" else WAN_14B_BASE_DCP
    )
    second = common.make_wan21_components(size=size)
    second["net"].dim += 1
    second["conditioner"].text.input_key.append("test_only_embedding")
    second["lora"].rank += 1
    assert first == expected


@pytest.mark.parametrize("size", ["1p3b", "14b"])
def test_logistic_latent_builder_does_not_share_model_or_recovery_state(size):
    from method.configs.builders.logistic import make_latent_config

    first = make_latent_config(size=size)
    expected = copy.deepcopy(first)
    changed = make_latent_config(size=size)
    changed.model.config.discriminators[0]["representor"]["layers"][0] = 7
    changed.model.config.discriminators[0]["tracker"]["hidden_dim"] += 8
    changed.optimizer.lr *= 2
    changed.checkpoint.keys_not_to_resume.append("model")
    make_latent_config(size="14b" if size == "1p3b" else "1p3b")
    assert first == expected
    assert make_latent_config(size=size) == expected


def test_logistic_kwargs_forward_to_the_matching_config_fields():
    from method.configs.builders.logistic import make_config

    shape = (1, 16, 21, 60, 104)
    cuts = (13, 16, 18)
    cfg = make_config(
        critic_steps=3, tracker_context_parallel=True,
        context_parallel_size=4, fsdp_shard_size=8,
        decoder_pipeline_stages=4, decoder_pipeline_temporal_chunk_size=1,
        decoder_pipeline_input_shape=shape, decoder_pipeline_cuts=cuts,
        representor_compute_dtype="fp32", job_name="builder-kwargs",
    )
    model = cfg.model.config
    assert (model.loss_mode, model.critic_steps) == ("logistic", 3)
    assert model.tracker_context_parallel
    assert cfg.model_parallel.context_parallel_size == 4 and model.fsdp_shard_size == 8
    assert model.decoder_pipeline_stages == 4
    assert model.decoder_pipeline_temporal_chunk_size == 1
    assert tuple(model.decoder_pipeline_input_shape) == shape
    assert tuple(model.decoder_pipeline_cuts) == cuts
    assert model.discriminators[0]["representor"]["compute_dtype"] == "fp32"
    assert cfg.job.name == "builder-kwargs"


def test_logistic_builder_has_no_cross_method_objective_switch():
    from method.configs.builders.logistic import make_config

    with pytest.raises(TypeError, match="loss_mode"):
        make_config(loss_mode="nextgan")


def test_tbsm_decoder_kwargs_remain_available():
    from method.configs.builders.tbsm import make_config

    shape = (1, 16, 21, 60, 104)
    cfg = make_config(
        decoder_pipeline_stages=4, decoder_pipeline_temporal_chunk_size=2,
        decoder_pipeline_input_shape=shape,
    )
    assert cfg.model.config.decoder_pipeline_stages == 4
    assert cfg.model.config.decoder_pipeline_temporal_chunk_size == 2
    assert tuple(cfg.model.config.decoder_pipeline_input_shape) == shape


def test_shared_builders_preserve_structured_model_and_nested_schemas():
    from method.backbones.lora import LoRAConfig
    from method.models.nextgan import GANVideoConfig
    from method.models.nextgan2 import NextGAN2VideoConfig
    from method.models.tbsm import TBSMVideoConfig
    from method.runtime.selective_activation_checkpoint import SACConfig

    schemas = (GANVideoConfig, GANVideoConfig, TBSMVideoConfig, NextGAN2VideoConfig)
    for recipe, schema in zip(RECIPES, schemas, strict=True):
        cfg = _make(recipe)
        assert OmegaConf.get_type(cfg.model.config) is schema
        assert OmegaConf.get_type(cfg.model.config.lora) is LoRAConfig
        assert OmegaConf.get_type(cfg.model.config.net.sac_config) is SACConfig
        assert cfg.model.config._get_flag("allow_objects")
        assert cfg.model._recursive_ is False
