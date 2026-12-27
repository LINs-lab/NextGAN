"""Admission checks for the recorded 16-GPU, full-81-frame NextGAN experiment."""

import glob
import hashlib
import json
import re
import tempfile
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
NAME = "wan14b-f81-gb16"
RECIPE = json.loads((DIRECTORY / "recipe.json").read_bytes())


def prepare(args, action):
    if action != "train" or args.set:
        raise ValueError(f"{NAME} is a fixed training preset. Use check, plan or train without --set.")
    if (args.nnodes, args.nproc_per_node) != (RECIPE["nodes"], RECIPE["gpus_per_node"]):
        raise ValueError(f"{NAME} requires --nnodes 2 --nproc-per-node 8.")
    args.experiment = [[RECIPE["experiment"]]]
    args.set = [
        f"dataloader_train.batch_size={RECIPE['batch_size']}",
        f"trainer.grad_accum_iter={RECIPE['grad_accum_iter']}",
    ]


def normalize(value, root):
    """Remove only the input mount prefix and process-local function addresses."""
    if isinstance(value, dict):
        return {k: normalize(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize(v, root) for v in value]
    if isinstance(value, str):
        if value.startswith(root + "/"):
            return "$DATA_ROOT" + value[len(root) :]
        return re.sub(r"^(<function .+) at 0x[0-9a-fA-F]+>$", r"\1>", value)
    return value


def expected_config(resume=None):
    reference = json.loads((DIRECTORY / "reference-config.json").read_bytes())
    if resume is not None:
        reference["checkpoint"].update(
            load_path=str(resume), load_training_state="True", prefer_load_path="True"
        )
    return reference


def verify_sources():
    source = DIRECTORY.parents[1]
    for path, key in (
        ("method/configs/experiments/nextgan/wan21_14b_latent_dit.py", "entry_sha256"),
        ("method/backbones/wan21.py", "backbone_patched_sha256"),
    ):
        if hashlib.sha256((source / path).read_bytes()).hexdigest() != RECIPE[key]:
            raise ValueError(f"Source differs from the training run: {path}")


def verify_config(cfg, root, resume):
    import yaml
    from third_party.imaginaire.lazy_config.lazy import LazyConfig

    # Use the serializer used by the trainer to produce its own config.yaml.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        LazyConfig.save_yaml(cfg, str(path))
        actual = normalize(yaml.safe_load(path.read_bytes()), str(root))
    expected = expected_config(resume)
    if actual != expected:
        changed = sorted(
            key for key in set(actual) | set(expected) if actual.get(key) != expected.get(key)
        )
        raise ValueError(f"Configuration differs from the recorded Wan 14B run in {changed}")


def verify_assets(cfg):
    expected_shards = [f"shard-{n:05d}.tar" for n in range(RECIPE["training_shards"])]
    shards = sorted(Path(p) for p in glob.glob(cfg.dataloader_train.tar_path_pattern))
    if [s.name for s in shards] != expected_shards or any(
        not s.is_file() or not s.stat().st_size for s in shards
    ):
        raise ValueError(
            "Expected all 970 nonempty training shards from shard-00000.tar to shard-00969.tar"
        )
    base = Path(cfg.model.config.pretrained_dcp)
    proof = json.loads((DIRECTORY / "provenance.json").read_bytes())
    from recipes.wan14b_f81_gb16.base_weights import tensor_fingerprint

    if tensor_fingerprint(base) != proof["base_tensor_sha256"]:
        raise ValueError("Wan 14B base tensor names, shapes, dtypes or weights differ from the reference")


def verify_start(selected, requested):
    if requested is None:
        if selected is not None:
            raise ValueError(
                "G0 training requires a fresh output directory. A training checkpoint was discovered."
            )
        return
    if selected is None or Path(selected).resolve() != requested:
        raise ValueError("The trainer selected a different checkpoint than --resume")
    parent_config = requested.parent.parent / "config.yaml"
    if not parent_config.is_file():
        raise ValueError("Supply the parent config.yaml alongside checkpoints from a reproduced run")
    import yaml

    parent = yaml.safe_load(parent_config.read_bytes())
    base = Path(parent["model"]["config"]["pretrained_dcp"])
    asset_suffix = Path("pretrained/wan_base/native") / RECIPE["initialization"]
    if base.parts[-len(asset_suffix.parts) :] != asset_suffix.parts:
        raise ValueError("Parent checkpoint uses a different Wan initialization")
    normalized = normalize(parent, str(base.parents[len(asset_suffix.parts) - 1]))
    parent_resume = normalized["checkpoint"]["load_path"] or None
    if normalized != expected_config(parent_resume):
        raise ValueError("Parent checkpoint configuration differs from the released training recipe")
    from torch.distributed.checkpoint import FileSystemReader

    keys = FileSystemReader(requested / "model").read_metadata().state_dict_metadata
    if "generator_ema.updates" not in keys or not any(k.startswith("generator_ema.shadow_") for k in keys):
        raise ValueError("The checkpoint is missing generator EMA state")


def verify_b300_runtime(torch):
    from importlib.metadata import version

    if torch.__version__ != "2.14.1+cu130" or version("transformer-engine-torch") != "2.12.0":
        raise ValueError("This preset uses PyTorch 2.14.1+cu130 and Transformer Engine 2.12.0")
    if torch.cuda.device_count() != RECIPE["gpus_per_node"]:
        raise ValueError("Each node must expose eight B300 GPUs")
    for device in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(device)
        if (props.major, props.minor) != (10, 3) or props.total_memory <= 250 * 2**30:
            raise ValueError(f"GPU {device} differs from the B300 training topology")
