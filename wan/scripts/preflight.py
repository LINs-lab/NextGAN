"""Inspect a full81 NextGAN2 feature-space recipe before launching training."""

import argparse
import importlib
import inspect
import json
import math
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path

from method.data.full81 import create_full81_dataloader
from third_party.imaginaire.utils.config_helper import override

RETIRED_VIDEO_MODEL_PREFIXES = (
    "method.models.feature_dmd_video.",
    "method.models.feature_dmd_5to1_video.",
    "method.models.standard_dmd_5to1_video.",
    "method.models.latent_dmd_5to1_video.",
    "method.models.tbsm_variational_video.",
)

VIDEO_MODEL_NAMES = {
    "method.models.nextgan.GANVideoModel",
    "method.models.tbsm.TBSMVideoModel",
    "method.models.nextgan2.NextGAN2VideoModel",
}


def _model_name(cfg):
    target = cfg.model._target_
    name = (
        target
        if isinstance(target, str)
        else (
            f"{target.__module__}.{target.__qualname__}"
            if inspect.isclass(target)
            else ""
        )
    )
    return name


def _uses_video_gan_representations(cfg):
    return (
        _model_name(cfg) == "method.models.nextgan.GANVideoModel"
        and any(
            field["representor"]["type"] != "latent_dit"
            for field in cfg.model.config.discriminators
        )
    )


def prepare_inference_steps(cfg, steps):
    """Validate the native solver grid before configuring inference NFE."""
    if type(steps) is not int or steps < 1:
        raise ValueError("Inference steps must be a positive integer")
    # The native solver consumes this exact prefix, followed by the clean
    # endpoint. Reject impossible or non-denoising schedules before GPU setup.
    sigma_max = float(cfg.model.config.get("rcm_sigma_max", 80.0))
    middle = tuple(cfg.model.config.get("rcm_mid_timesteps", (1.3, 1.0, 0.6)))
    if not math.isfinite(sigma_max) or sigma_max <= 0:
        raise ValueError("Inference sigma_max must be finite and positive")
    if len(middle) < steps - 1:
        raise ValueError(
            f"RCM schedule has {len(middle)} intermediate points, need {steps - 1}"
        )
    times = (math.atan(sigma_max), *(float(t) for t in middle[: steps - 1]), 0.0)
    if not all(math.isfinite(t) for t in times) or not all(
        a > b for a, b in zip(times, times[1:])
    ):
        raise ValueError(
            "Inference RCM timesteps must be finite and strictly decreasing to zero"
        )
    cfg.model.config.max_simulation_steps = max(
        cfg.model.config.max_simulation_steps, steps
    )


def prepare_inference_parallel(
    cfg, *, context_parallel_size, fsdp_shard_size, state_shape
):
    """Apply sampling topology consistently to Wan, trackers and its decoder."""
    cfg.model_parallel.context_parallel_size = context_parallel_size
    model = cfg.model.config
    model.fsdp_shard_size = fsdp_shard_size
    if is_feature_recipe(cfg):
        # NextGAN2 preflight must reject excluded decoder layouts unchanged.
        return
    stages = int(model.decoder_pipeline_stages)
    if stages > 1 and context_parallel_size % stages:
        model.decoder_pipeline_stages = 1
        model.decoder_pipeline_temporal_chunk_size = 0
        model.decoder_pipeline_cuts = None
        model.decoder_pipeline_input_shape = None
    elif stages > 1:
        model.decoder_pipeline_input_shape = state_shape
    if "tracker_context_parallel_size" in model:
        model.tracker_context_parallel_size = context_parallel_size
        if _uses_video_gan_representations(cfg) and model.decoder_pipeline_stages > 1:
            model.tracker_context_parallel_size = min(
                context_parallel_size, model.decoder_pipeline_stages
            )


def inference_metadata(cfg, model):
    """Record the loaded weights and native RCM time grid in every sampler."""
    return {
        "strict_checkpoint": bool(cfg.checkpoint.strict_resume),
        "weight_selection": "ema" if hasattr(model, "generator_ema") else "raw",
        "sigma_max": float(cfg.model.config.get("rcm_sigma_max", 80.0)),
        "rcm_mid_timesteps": [
            float(t) for t in cfg.model.config.get("rcm_mid_timesteps", (1.3, 1.0, 0.6))
        ],
    }


def _feature_model_types():
    from method.models.nextgan2 import NextGAN2VideoModel

    return {NextGAN2VideoModel}


def is_feature_recipe(cfg):
    """Identify NextGAN2 and reject retired methods before distributed setup."""
    target = cfg.model._target_
    target_name = _model_name(cfg)
    if target_name.startswith(RETIRED_VIDEO_MODEL_PREFIXES):
        raise ValueError(f"Retired video method target: {target_name}")
    models = _feature_model_types()
    if isinstance(target, str):
        names = {f"{model.__module__}.{model.__qualname__}" for model in models}
        if target_name.startswith(("method.models.nextgan2_", "method.models.nextgan2.")) and target_name not in names:
            raise ValueError(f"Retired NextGAN2 model target: {target}")
        # Resolve the supplied name directly before distributed setup. Deleted
        # module/class names are not translated to current implementations.
        module, class_name = target_name.rsplit(".", 1)
        getattr(importlib.import_module(module), class_name)
        return target_name in names
    return target in models


def verify_training_recipe(cfg, *, world_size=None):
    """Check NextGAN2 geometry and reject retired GAN objectives."""
    verify_gan_objective(cfg)
    verify_video_feature_policy(cfg)
    if is_feature_recipe(cfg):
        verify_config(cfg)
    if _model_name(cfg) in VIDEO_MODEL_NAMES:
        verify_parallel_layout(cfg, world_size=world_size)


def verify_gan_objective(cfg):
    """Validate the two supported scalar-energy objectives before GPU setup."""
    name = _model_name(cfg)
    if name == "method.models.nextgan.GANVideoModel":
        model = cfg.model.config
        if model.loss_mode not in {"logistic", "nextgan"}:
            raise ValueError(
                "Retired or unknown GAN objective; choose Logistic GAN or NextGAN"
            )


def _keyword_options(constructor):
    return {
        name
        for name, parameter in inspect.signature(constructor).parameters.items()
        if parameter.kind in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
    }


def _verify_options(options, allowed, scope):
    if not isinstance(options, Mapping):
        raise TypeError(f"{scope} must be a mapping")
    unexpected = set(options) - set(allowed)
    if unexpected:
        raise ValueError(f"Unsupported {scope} options: {sorted(unexpected)}")


def _verify_video_options(cfg, model_name):
    """Check only representation-model options against their live interfaces."""
    from method.backbones.wan21 import WanModel
    from method.models.nextgan import GANVideoConfig
    from method.models.nextgan2 import NextGAN2VideoConfig
    from method.models.tbsm import TBSMVideoConfig
    from method.objectives.gan import VideoRepresentationDiscriminator
    from method.objectives.nextgan2 import NextGAN2Scattering
    from method.objectives.tbsm import RepresentationScattering
    from method.objectives.tracker import TextConditionedTracker
    from method.representations.factory import REPRESENTOR_TYPES

    schema, field_name, objective = {
        "method.models.nextgan.GANVideoModel": (
            GANVideoConfig, "discriminators", VideoRepresentationDiscriminator,
        ),
        "method.models.tbsm.TBSMVideoModel": (
            TBSMVideoConfig, "matchers", RepresentationScattering,
        ),
        "method.models.nextgan2.NextGAN2VideoModel": (
            NextGAN2VideoConfig, "matchers", NextGAN2Scattering,
        ),
    }[model_name]
    model = cfg.model.config
    _verify_options(model, (field.name for field in fields(schema)), "model")
    _verify_options(
        model.net, _keyword_options(WanModel) | {"_target_", "_recursive_"}, "model.net"
    )
    # These arguments are supplied by the field factories rather than recipes.
    params = _keyword_options(objective) - {"representor", "tracker", "force_math_attention"}
    # EnergyTracker forwards its trunk kwargs through *args/**kwargs. Use the
    # trunk's explicit signature; reduction and math-attention choices remain
    # owned by the objective factory, and dimensions come from the two inputs.
    tracker = _keyword_options(TextConditionedTracker) - {"text_dim", "feat_dim"}
    for index, field in enumerate(model.get(field_name, [])):
        scope = f"model.{field_name}[{index}]"
        _verify_options(field, {"representor", "tracker", "params"}, scope)
        rep = field["representor"]
        representor_type = str(rep.get("type", "")).lower()
        constructor = REPRESENTOR_TYPES.get(representor_type)
        if constructor is None:
            raise ValueError(f"Unsupported {scope}.representor input space: {representor_type!r}")
        _verify_options(rep, _keyword_options(constructor) | {"type"}, scope + ".representor")
        _verify_options(field["tracker"], tracker, scope + ".tracker")
        _verify_options(field.get("params", {}), params, scope + ".params")


def verify_video_feature_policy(cfg):
    """Reject retired heads and clean latent feature settings before GPU setup."""
    model_name = _model_name(cfg)
    if model_name not in VIDEO_MODEL_NAMES:
        return
    _verify_video_options(cfg, model_name)
    model = cfg.model.config
    try:
        guidance_scale = float(model.get("guidance_scale", 1.0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("guidance_scale must be finite") from exc
    if not math.isfinite(guidance_scale):
        raise ValueError("guidance_scale must be finite")
    fields = model.get("discriminators", model.get("matchers", []))
    if any(str(field["representor"]["type"]).lower() == "latent_dit" for field in fields):
        from method.runtime.latent_features import validate_spatial_pool

        validate_spatial_pool(model.get("latent_feature_spatial_pool", (1, 1)))
    for field in fields:
        rep = field["representor"]
        if str(rep["type"]).lower() == "latent_dit":
            from method.representations.latent_dit import validate_latent_layers

            validate_latent_layers(rep.get("layers", (11,)))
    if any(str(field["representor"]["type"]).lower() == "latent_dit" for field in fields):
        # Validate before inference drops TBSM's training-only matchers. Tensor
        # shapes alone cannot identify an old layer selection or pooling policy.
        if (
            len(fields) != 3
            or any(str(field["representor"]["type"]).lower() != "latent_dit" for field in fields)
            or [tuple(field["representor"].get("layers", ())) for field in fields]
            != [(7,), (11,), (15,)]
        ):
            raise ValueError("Latent-DiT input space requires three independent layers 7/11/15 in order")
        pools = {1536: (1, 1), 5120: (2, 2)}
        expected_pool = pools.get(model.net.dim)
        if expected_pool is None:
            raise ValueError("Latent-DiT recipes require a supported Wan 1.3B or 14B backbone width")
        if validate_spatial_pool(model.get("latent_feature_spatial_pool", (1, 1))) != expected_pool:
            raise ValueError(f"Latent-DiT requires spatial pooling {expected_pool} for this Wan size")


def verify_parallel_layout(cfg, *, world_size=None):
    """Validate the actual Wan attention and FSDP layout before initializing GPUs."""
    cp, shard = (
        cfg.model_parallel.context_parallel_size,
        cfg.model.config.fsdp_shard_size,
    )
    accumulation = cfg.trainer.grad_accum_iter
    if any(type(value) is not int or value < 1 for value in (cp, shard, accumulation)):
        raise ValueError("Parallel and accumulation settings must be positive integers")
    net = cfg.model.config.net
    if (
        net.get("context_parallel_backend", "ulysses") == "ulysses"
        and net.num_heads % cp
    ):
        raise ValueError(
            "Wan Ulysses num_heads must be divisible by context parallel size"
        )
    if world_size is not None:
        if (
            type(world_size) is not int
            or world_size < 1
            or world_size % cp
            or world_size % shard
        ):
            raise ValueError(
                "Total GPUs must be a positive multiple of both CP and FSDP shard size"
            )
    model = cfg.model.config
    tracker_cp = model.get("tracker_context_parallel_size")
    if model.get("tracker_context_parallel", False) and tracker_cp is not None:
        if type(tracker_cp) is not int or tracker_cp < 1:
            raise ValueError("tracker_context_parallel_size must be a positive integer")
        if tracker_cp < cp and cp % tracker_cp:
            raise ValueError("Smaller tracker CP must divide Wan context parallel size")
        if world_size is not None and world_size % tracker_cp:
            raise ValueError("tracker_context_parallel_size must divide total GPUs")
    if (
        _uses_video_gan_representations(cfg)
        and model.decoder_pipeline_stages > 1
        and model.get("tracker_context_parallel", False)
    ):
        effective_tracker_cp = cp if tracker_cp is None else tracker_cp
        if model.decoder_pipeline_stages % effective_tracker_cp:
            raise ValueError(
                "Video GAN tracker CP must divide decoder pipeline stages so each "
                "decoder subgroup receives all token gradients"
            )


def prepare_checkpoint_inference(
    cfg, checkpoint, *, num_frames, strict=False, retain_matchers=False
):
    """Require complete latent/EMA state and select model-only inference loading."""
    verify_gan_objective(cfg)
    verify_video_feature_policy(cfg)
    retained = is_feature_recipe(cfg)
    model = cfg.model.config
    fields = model.get("discriminators", model.get("matchers", []))
    requires_exact = retained or model.get("generator_ema_beta") is not None or (
        _model_name(cfg) in VIDEO_MODEL_NAMES
        and any(field["representor"]["type"] == "latent_dit" for field in fields)
    )
    # A prepared TBSM config may already omit its training-only fields. Keep
    # its explicit strict setting when preparing it again or loading a pickle.
    strict_model = bool(
        strict
        or requires_exact
        or (_model_name(cfg) in VIDEO_MODEL_NAMES and cfg.checkpoint.strict_resume)
    )
    if strict_model and cfg.checkpoint.dcp_allow_mismatched_size:
        raise ValueError(
            "Latent-DiT/strict inference requires exact checkpoint tensor sizes"
        )
    if retained:
        verify_config(cfg)
        if num_frames != 81:
            raise ValueError("Retained NextGAN2 inference requires full81 geometry")
    elif not retain_matchers and "matchers" in cfg.model.config:
        cfg.model.config.matchers = []
    if getattr(cfg.checkpoint, "_is_frozen", False):
        cfg.checkpoint._is_frozen = False
    cfg.checkpoint.load_path = str(checkpoint)
    cfg.checkpoint.prefer_load_path = True
    cfg.checkpoint.load_training_state = False
    cfg.checkpoint.strict_resume = strict_model
    if _model_name(cfg) in VIDEO_MODEL_NAMES:
        # Saved training overrides must not skip the model/EMA or request a
        # scheduler without inference optimizers. Strict tensor loading alone
        # cannot protect against keys_to_resume_during_load() returning no model.
        cfg.checkpoint.keys_not_to_resume = []
        cfg.checkpoint.only_load_scheduler_state = False
    return retained


def verify_config(cfg):
    if not is_feature_recipe(cfg):
        raise ValueError("Expected a retained feature-space NextGAN2 model")
    verify_video_feature_policy(cfg)
    model = cfg.model.config
    if model.decoder_pipeline_stages != 1:
        raise ValueError("NextGAN2 requires a single-stage decoder")
    if (
        cfg.dataloader_train._target_ is not create_full81_dataloader
        or cfg.dataloader_val._target_ is not create_full81_dataloader
    ):
        raise ValueError("Both loaders must retain the full81 validator")
    if model.tokenizer.chunk_duration != 81:
        raise ValueError("Expected full81 tokenizer geometry")
    target = cfg.model._target_
    if isinstance(target, str):
        module, name = target.rsplit(".", 1)
        target = getattr(importlib.import_module(module), name)
    if target not in _feature_model_types():
        raise ValueError("Expected a retained feature-space NextGAN2 model")
    types = tuple(matcher["representor"]["type"] for matcher in model.matchers)
    latent_route = types == ("latent_dit",) * 3
    if not latent_route and types not in {
        ("internvideo_next", "dinov3"), ("dinov3", "vjepa2", "videomae_v2"),
    }:
        raise ValueError("Unsupported NextGAN2 discriminator input space or video combination")
    if not latent_route and tuple(model.latent_feature_spatial_pool) != (1, 1):
        raise ValueError("NextGAN2 external representors require spatial pooling (1, 1)")
    for matcher in model.matchers:
        rep = matcher["representor"]
        if latent_route:
            if rep["feat_dim"] != model.net.dim:
                raise ValueError("NextGAN2 feature dimension must match the Wan block width")
        tracker = matcher["tracker"]
        if tracker.get("compute_dtype", "fp32") not in {"fp32", "float32"}:
            raise ValueError("NextGAN2 requires an FP32 tracker")
    verify_parallel_layout(cfg)
    cp = cfg.model_parallel.context_parallel_size
    return dict(
        model=target.__name__,
        frames=81,
        shared_time=latent_route,
        shared_gaussian=latent_route,
        query_space="feature",
        target_space="feature",
        fields=len(model.matchers),
        noise_range=[0.0, 1000.0] if latent_route else None,
        noise_shift=1.0 if latent_route else None,
        cp=cp,
        grad_accum=cfg.trainer.grad_accum_iter,
        max_iter=cfg.trainer.max_iter,
        lr=cfg.optimizer.lr,
        tracker_lr=model.tracker_lr,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Python recipe path or module")
    parser.add_argument(
        "--gpus", type=int, help="Total GPUs, to calculate the effective global batch"
    )
    parser.add_argument(
        "--check-assets", action="store_true",
        help="Check nonempty asset paths only; not weight/shard completeness or integrity",
    )
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.config.endswith(".py") or "/" in args.config or "\\" in args.config:
        from third_party.imaginaire.utils.config_helper import get_config_module

        module = get_config_module(args.config)
    else:
        module = args.config
    cfg = override(importlib.import_module(module).make_config(), args.opts)
    result = verify_config(cfg)
    if args.gpus is not None:
        verify_parallel_layout(cfg, world_size=args.gpus)
        result["global_batch"] = (
            args.gpus
            // result["cp"]
            * result["grad_accum"]
            * cfg.dataloader_train.batch_size
        )
    if args.check_assets:
        for path in [
            Path(cfg.model.config.pretrained_dcp) / ".metadata",
            Path(cfg.model.config.tokenizer.vae_pth),
            Path(cfg.model.config.unconditional_embedding_path),
        ]:
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
        for matcher in cfg.model.config.matchers:
            model_path = matcher["representor"].get("model_path")
            if model_path:
                path = Path(model_path)
                present = (
                    path.is_file() and path.stat().st_size > 0
                ) or (
                    path.is_dir() and next(path.iterdir(), None) is not None
                )
                if not present:
                    raise FileNotFoundError(path)
        result["asset_files_present"] = True
        result["asset_check_scope"] = "nonempty_paths_only"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
