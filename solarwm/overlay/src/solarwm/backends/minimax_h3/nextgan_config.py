"""CPU-safe, explicit contract for SGF with a frozen teacher and NextGAN2."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path

from solarwm.errors import ConfigurationError

DEFAULTS = {
    "feature_layers": [24],
    "spatial_pool": [2, 2],
    "representation_time": 0.5,
    "representation_noise_enabled": False,
    "hidden_dim": 1024,
    "depth": 4,
    "num_heads": 16,
    "mlp_dim": 4096,
    "spectral_norm": True,
    "max_sequence_length": 16384,
    "tracker_learning_rate": 1e-5,
    "loss_weight": 1.0,
}

# Execution choices do not change the objective or checkpoint tensor state.
# Keep them outside the algorithm contract so existing full resumes remain valid.
EXECUTION_DEFAULTS = {
    "reuse_fake_features": True,
    "tracker_sequence_parallel": True,
    "pool_before_gather": True,
}


def resolve_nextgan_options(options: Mapping) -> dict:
    if not isinstance(options, Mapping):
        raise ConfigurationError("train.nextgan2 must be a mapping")
    defaults = {**DEFAULTS, **EXECUTION_DEFAULTS}
    if set(options) - set(defaults):
        raise ConfigurationError(
            f"unknown nextgan2 options: {sorted(set(options) - set(defaults))}"
        )
    result = {**defaults, **options}
    layers = result["feature_layers"]
    if (
        not isinstance(layers, (tuple, list))
        or not layers
        or any(type(i) is not int or not 0 <= i < 50 for i in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ConfigurationError("nextgan2.feature_layers must be unique H3 block indices [0,50)")
    pool = result["spatial_pool"]
    if (
        not isinstance(pool, (tuple, list))
        or len(pool) != 2
        or any(type(i) is not int or i <= 0 for i in pool)
        or 24 % pool[0]
        or 42 % pool[1]
    ):
        raise ConfigurationError("nextgan2.spatial_pool must divide the H3 24x42 patch grid")
    for key in ("hidden_dim", "depth", "num_heads", "mlp_dim", "max_sequence_length"):
        if type(result[key]) is not int or result[key] <= 0:
            raise ConfigurationError(f"nextgan2.{key} must be a positive integer")
    if result["hidden_dim"] % result["num_heads"]:
        raise ConfigurationError("nextgan2 hidden_dim must be divisible by num_heads")
    for key in ("representation_noise_enabled", "spectral_norm", *EXECUTION_DEFAULTS):
        if type(result[key]) is not bool:
            raise ConfigurationError(f"nextgan2.{key} must be boolean")
    for key in ("representation_time", "tracker_learning_rate", "loss_weight"):
        value = result[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ConfigurationError(f"nextgan2.{key} must be finite")
        if key == "representation_time":
            if not 0 < value <= 1:
                raise ConfigurationError("nextgan2.representation_time must lie in (0,1]")
        elif value <= 0:
            raise ConfigurationError(f"nextgan2.{key} must be positive")
    result["feature_layers"], result["spatial_pool"] = list(layers), list(pool)
    return result


def algorithm_contract(config: Mapping) -> dict:
    # Read only packaged provenance; do not import torch or access model/data paths.
    provenance = json.loads((Path(__file__).parent / "_nextgan/PROVENANCE.json").read_text())
    return {
        "objective": "hidden_alpha_variational_tbsm_v1",
        "student_initialization_stage": "stage0p5",
        "rollout_exit": {"policy": "fixed_final", "index": 3, "denoiser_evaluations": 4},
        "generator_gradient": "query_and_bearing",
        "feature_normalization": "token_l2_sqrt_c",
        "bearing": "raw_displacement",
        "modality": "target_video_only_with_solarwm_silence_condition",
        "tracker_updates_per_student": 1,
        "options": {
            k: v
            for k, v in resolve_nextgan_options(config["train"]["nextgan2"]).items()
            if k not in EXECUTION_DEFAULTS
        },
        "source_sha256": {k: v["source_sha256"] for k, v in provenance["files"].items()},
    }


def checkpoint_weight_identity(spec: Mapping) -> dict:
    """Pin actual frozen R weights, not just a path or the reported step number."""
    root = Path(spec["path"])
    if root.is_file():
        root = root.parent
    name = (
        "ema.pt"
        if (root / "checkpoint-manifest.json").is_file()
        else "adapter_model_ema.safetensors"
    )
    path = root / name
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {
        "stage": spec["stage"],
        "weight_source": spec["weight_source"],
        "component": name,
        "sha256": digest.hexdigest(),
    }
