#!/usr/bin/env python3
"""List, check and run the retained Wan2.1 experiments from any directory.

Listing and command planning use only the Python standard library. Runtime
checks import the installed training environment, without constructing a model.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import importlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
METHODS = ("nextgan", "nextgan2", "logistic", "tbsm")
REGISTRY = "method.configs.experiments.rcm.registry_distill"
RESUME_KEYS = {
    "checkpoint.load_path", "checkpoint.prefer_load_path", "checkpoint.load_training_state",
    "checkpoint.strict_resume", "checkpoint.keys_not_to_resume", "checkpoint.only_load_scheduler_state",
    "checkpoint.dcp_allow_mismatched_size",
}


class ReproductionError(ValueError):
    pass


@dataclass(frozen=True)
class Experiment:
    identifier: str
    module: str
    config: str
    native: str | None = None


def catalog(root=ROOT):
    result = []
    for method in METHODS:
        for path in sorted((root / "method/configs/experiments" / method).glob("wan21_*.py")):
            result.append(Experiment(
                f"{method}/{path.stem}", f"method.configs.experiments.{method}.{path.stem}",
                path.relative_to(root).as_posix(),
            ))
    return result


def native_catalog():
    try:
        importlib.import_module(REGISTRY).make_config()
        from hydra.core.config_store import ConfigStore

        return [Experiment("rcm/" + name.removesuffix(".yaml"), REGISTRY,
                           REGISTRY.replace(".", "/") + ".py", name.removesuffix(".yaml"))
                for name in sorted(ConfigStore.instance().list("experiment"))]
    except ImportError as exc:
        raise ReproductionError(f"Native registry discovery needs the installed runtime ({exc}); use uv run --no-sync.") from exc


def select_experiments(args):
    available = catalog()
    if args.rcm_experiment:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", args.rcm_experiment):
            raise ReproductionError("Use one registered rCM experiment name, without Hydra operators.")
        return [Experiment("rcm/" + args.rcm_experiment, REGISTRY,
                           REGISTRY.replace(".", "/") + ".py", args.rcm_experiment)]
    if args.all:
        return available
    requested = [item for group in args.experiment or [] for item in group]
    if not requested:
        raise ReproductionError("Select --experiment ID (repeatable) or --all; run 'list' for IDs.")
    aliases = {}
    for index, experiment in enumerate(available, 1):
        for alias in (experiment.identifier, experiment.module, experiment.config, str(index)):
            aliases[alias] = experiment
    result = []
    for name in requested:
        if name not in aliases:
            raise ReproductionError(f"Unknown experiment {name!r}; run 'list'.")
        if aliases[name] not in result:
            result.append(aliases[name])
    return result


def absolute(value):
    return Path(value).expanduser().resolve()


def runtime_environment(args):
    env = dict(os.environ)
    env["RCM_DATA_ROOT"] = str(absolute(args.data_root or env.get("RCM_DATA_ROOT") or ROOT / "data"))
    env["IMAGINAIRE_OUTPUT_ROOT"] = str(absolute(
        args.output_root or env.get("IMAGINAIRE_OUTPUT_ROOT") or ROOT / "checkpoints"
    ))
    # torchrun runs from ROOT; preserve the caller's relative import paths.
    inherited = [str(absolute(path or ".")) for path in env["PYTHONPATH"].split(os.pathsep)] if env.get("PYTHONPATH") else []
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *inherited])
    return env


def experiment_environment(env, experiment):
    result = dict(env)
    result["IMAGINAIRE_OUTPUT_ROOT"] = str(Path(env["IMAGINAIRE_OUTPUT_ROOT"]) / experiment.identifier)
    return result


def topology(args):
    processes = args.nproc_per_node
    if processes is None:
        value = os.environ.get("NPROC_PER_NODE")
        try:
            processes = int(value) if value is not None else None
        except ValueError as exc:
            raise ReproductionError("NPROC_PER_NODE must be an integer.") from exc
    if processes is None or processes < 1 or args.nnodes < 1:
        raise ReproductionError("Set --nproc-per-node (or NPROC_PER_NODE) and positive --nnodes.")
    if args.nnodes > 1:
        if args.node_rank is None or not 0 <= args.node_rank < args.nnodes:
            raise ReproductionError("Multi-node runs require --node-rank in [0, nnodes).")
        if not args.master_addr:
            raise ReproductionError("Multi-node runs require --master-addr (or MASTER_ADDR).")
    elif args.node_rank not in (None, 0):
        raise ReproductionError("Single-node runs use node rank 0.")
    if not 1 <= args.master_port <= 65535:
        raise ReproductionError("--master-port must be in 1..65535.")
    return processes, processes * args.nnodes


def train_overrides(args, experiment):
    result = [f"experiment={experiment.native}"] if experiment.native else []
    for item in args.set or []:
        if "=" not in item:
            raise ReproductionError("Each --set must be a Hydra key=value override.")
        key = item.split("=", 1)[0].lstrip("+~")
        if key == "experiment":
            raise ReproductionError("Select native rCM with --rcm-experiment, not --set experiment=.")
        if key == "checkpoint" or key in RESUME_KEYS:
            raise ReproductionError(f"Use --resume for {key}; partial restoration overrides are not accepted.")
        result.append(item)
    if args.resume:
        result.extend([
            "checkpoint.load_path=" + json.dumps(str(absolute(args.resume))),
            "checkpoint.prefer_load_path=True", "checkpoint.load_training_state=True",
            "checkpoint.strict_resume=True", "checkpoint.keys_not_to_resume=[]",
            "checkpoint.only_load_scheduler_state=False", "checkpoint.dcp_allow_mismatched_size=False",
        ])
    return result


def build_command(args, experiment, action):
    processes, _ = topology(args)
    command = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={processes}",
               "--max_restarts=0"]
    if args.nnodes == 1:
        command.append("--standalone")
    else:
        command.extend([f"--nnodes={args.nnodes}", f"--node_rank={args.node_rank}",
                        f"--master_addr={args.master_addr}", f"--master_port={args.master_port}"])
    if action == "train":
        command.extend(["--module", "scripts.train", "--config=" + experiment.config])
        overrides = train_overrides(args, experiment)
        if overrides:
            command.extend(["--", *overrides])
    else:
        if experiment.native:
            raise ReproductionError("Native rCM sampling uses its native callbacks; sample_checkpoint does not support its config.")
        if args.set or args.resume:
            raise ReproductionError("sample accepts its explicit sampling options; --set/--resume are train-only.")
        if not args.checkpoint or not args.sample_output:
            raise ReproductionError("sample requires --checkpoint and --sample-output.")
        if args.sample_cp is None or args.sample_fsdp is None:
            raise ReproductionError("sample requires explicit --sample-cp and --sample-fsdp.")
        if min(args.sample_cp, args.sample_fsdp) < 1:
            raise ReproductionError("Sampling CP and FSDP must be positive.")
        _, world = topology(args)
        if world % args.sample_cp or world % args.sample_fsdp:
            raise ReproductionError("Sampling world size must be a multiple of both CP and FSDP.")
        if any(step < 1 or step > 4 for step in args.steps) or args.fps < 1 or not math.isfinite(args.guidance_scale):
            raise ReproductionError("Sampling requires steps in 1..4, positive FPS and finite guidance.")
        command.extend([
            "--module", "scripts.sample_checkpoint", "--config-module", experiment.module,
            "--checkpoint", str(absolute(args.checkpoint)), "--output-dir", str(absolute(args.sample_output)),
            "--context-parallel-size", str(args.sample_cp), "--fsdp-shard-size", str(args.sample_fsdp),
            "--strict-checkpoint", "--steps", *(str(step) for step in args.steps),
            "--seed", str(args.seed), "--fps", str(args.fps), "--guidance-scale", str(args.guidance_scale),
        ])
        if args.prompt is not None:
            command.extend(["--prompt", args.prompt])
        if args.text_model:
            command.extend(["--text-model", str(absolute(args.text_model))])
        if args.unconditional_embedding:
            command.extend(["--unconditional-embedding-path", str(absolute(args.unconditional_embedding))])
    return command


def printable(command, env):
    assignments = [f"{name}={env[name]}" for name in ("RCM_DATA_ROOT", "IMAGINAIRE_OUTPUT_ROOT", "PYTHONPATH")]
    return f"(cd {shlex.quote(str(ROOT))} && {shlex.join(['env', *assignments, *command])})"


def get(options, name, default=None):
    return options.get(name, default) if hasattr(options, "get") else getattr(options, name, default)


def target_name(value):
    if isinstance(value, str):
        return value
    if callable(value):
        return value.__module__ + "." + value.__qualname__
    return ""


def require_asset(value, label, *, dcp=False):
    if value is None or str(value) in ("", "???"):
        raise ReproductionError(f"Missing {label}; supply the matching local asset path.")
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    if dcp or path.suffix == ".dcp" or (path.is_dir() and (path / ".metadata").is_file()):
        if not (path / ".metadata").is_file() or not (path / ".metadata").stat().st_size:
            raise ReproductionError(f"Missing DCP metadata for {label}: {path}")
        from torch.distributed.checkpoint import FileSystemReader

        try:
            metadata = FileSystemReader(path).read_metadata()
            if not metadata.storage_data:
                raise ValueError("no stored payload references")
            sizes = {}
            for location in metadata.storage_data.values():
                payload = path / location.relative_path
                if payload not in sizes:
                    if not payload.is_file():
                        raise ReproductionError(f"Missing DCP payload for {label}: {payload}")
                    sizes[payload] = payload.stat().st_size
                if location.offset < 0 or location.length < 0 or sizes[payload] < location.offset + location.length:
                    raise ReproductionError(f"Truncated or invalid DCP payload for {label}: {payload}")
        except ReproductionError:
            raise
        except Exception as exc:
            raise ReproductionError(f"Unreadable DCP metadata for {label}: {path}") from exc
    elif path.is_file():
        if not path.stat().st_size:
            raise ReproductionError(f"Empty {label}: {path}")
    elif not path.is_dir() or next(path.iterdir(), None) is None:
        raise ReproductionError(f"Missing or empty {label}: {path}")


def check_checkpoint(path, *, full=False, roles=("net", "tracker"), multi=True):
    path = absolute(path)
    parts = ["model"]
    if full:
        parts += (["optim", "scheduler"] if not multi else
                  [f"{kind}_{role}" for kind in ("optim", "scheduler") for role in roles])
        parts.append("trainer")
    for part in parts:
        require_asset(path / part, "checkpoint " + part, dcp=True)


def check_output(path):
    path = Path(path)
    if path.exists() and not path.is_dir():
        raise ReproductionError(f"Output root is not a directory: {path}")
    ancestor = path
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise ReproductionError(f"Output parent is not a directory: {ancestor}")
    if not os.access(ancestor, os.W_OK):
        raise ReproductionError(f"Output parent is not writable: {ancestor}")


def check_data(loader, label, *, required=False):
    pattern = get(loader, "tar_path_pattern")
    if not pattern:
        if required:
            raise ReproductionError("Training requires a real configured dataset; dummy/native placeholder loaders are not reproduction inputs.")
        return
    pattern = str(pattern if Path(pattern).is_absolute() else ROOT / pattern)
    excluded = {
        item for value in get(loader, "exclude_path_patterns", [])
        for item in glob.glob(str(value if Path(value).is_absolute() else ROOT / value))
    }
    if not any(item not in excluded and Path(item).is_file() and Path(item).stat().st_size
               for item in glob.glob(pattern)):
        raise ReproductionError(f"No {label} shards match the configured split: {pattern}")


def check_training_restore(cfg, model, experiment):
    from third_party.imaginaire.lazy_config import instantiate

    target = str(get(cfg.checkpoint.type, "_target_"))
    if "Checkpointer" not in target:
        raise ReproductionError("Cannot infer checkpoint components for this custom checkpointer.")
    loader = instantiate(cfg.checkpoint.type, cfg.checkpoint, cfg.job, callbacks=None)
    keys, path = loader.keys_to_resume_during_load()
    if path is None:
        return None
    if set(keys) != {"model", "optim", "scheduler", "trainer"}:
        raise ReproductionError("Incomplete training restore selection; use --resume with a full checkpoint.")
    if not cfg.checkpoint.strict_resume or cfg.checkpoint.dcp_allow_mismatched_size:
        raise ReproductionError("Reproduction restoration requires strict, size-matched checkpoint loading.")
    roles = ["net"]
    if experiment.native:
        if get(model, "net_fake_score") is not None:
            roles.append("fake_score")
    else:
        roles.append("discriminator" if "GANVideoModel" in str(cfg.model._target_) else "tracker")
    # Recipe-relative paths are interpreted from the same directory as train.py.
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    check_checkpoint(path, full=True, roles=roles, multi="VideoCheckpointer" in target)
    return str(path)


def check_optimizer(cfg, model, *, cpu_only=False):
    options = [cfg.optimizer]
    if get(model, "net_fake_score") is not None and get(model, "optimizer_fake_score") is not None:
        options.append(model.optimizer_fake_score)
    requested = [get(option, "optim_type", "adamw") for option in options]
    # GAN's discriminator selects its backend independently of the generator.
    if target_name(get(get(cfg, "model"), "_target_")) == "method.models.nextgan.GANVideoModel":
        requested.append("fusedadam")
    if "fusedadam" in requested and not cpu_only:
        try:
            importlib.import_module("method.runtime.fused_adam_dtensor")
        except (ImportError, OSError) as exc:
            raise ReproductionError(
                "The recipe requests fusedadam, but its compatible Transformer Engine backend is unavailable. "
                "Prepare that GPU dependency explicitly; reproduction will not silently fall back to AdamW."
            ) from exc
    return requested


def check_native_tokenizer(cfg):
    callbacks = get(cfg.trainer, "callbacks", {}) or {}
    if not any(
        target_name(get(callback, "_target_")) == "method.sampling.rcm_callbacks.EveryNDrawSample_Distill"
        and get(callback, "sample_fix", True)
        for callback in callbacks.values()
    ):
        return
    require_asset(cfg.model.config.text_encoder_path, "native fixed-prompt text encoder")
    from transformers import AutoTokenizer

    # Match the callback's relative local-directory lookup as well as its HF
    # cache lookup. Only the tokenizer is opened; no weights or network access.
    previous = Path.cwd()
    try:
        os.chdir(ROOT)
        AutoTokenizer.from_pretrained("google/umt5-xxl", local_files_only=True)
    except (OSError, ValueError) as exc:
        raise ReproductionError(
            "Native rCM fixed-prompt sampling requires the cached google/umt5-xxl tokenizer. "
            "Prepare its local cache alongside the configured text encoder weights."
        ) from exc
    finally:
        os.chdir(previous)


def load_config(args, experiment, action, env):
    os.environ.update({name: env[name] for name in ("RCM_DATA_ROOT", "IMAGINAIRE_OUTPUT_ROOT")})
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if action == "sample":
        from scripts.sample_checkpoint import prepare_config

        return prepare_config(argparse.Namespace(
            config_module=experiment.module, num_frames=81,
            context_parallel_size=args.sample_cp, fsdp_shard_size=args.sample_fsdp,
            guidance_scale=args.guidance_scale,
            unconditional_embedding_path=absolute(args.unconditional_embedding) if args.unconditional_embedding else None,
            checkpoint=absolute(args.checkpoint), strict_checkpoint=True,
        ), args.steps)
    from third_party.imaginaire.utils.config_helper import override
    cfg = importlib.import_module(experiment.module).make_config()
    return override(cfg, ["--", *train_overrides(args, experiment)])


def check_runtime(args, experiment, action, env, *, cpu_only=False):
    try:
        import torch
        from scripts.preflight import verify_training_recipe
        cfg = load_config(args, experiment, action, env)
        _, world = topology(args)
        verify_training_recipe(cfg, world_size=world)
        model = cfg.model.config
        cp = cfg.model_parallel.context_parallel_size
        shard = model.fsdp_shard_size
        if world % cp or world % shard:
            raise ReproductionError(f"{experiment.identifier}: world={world} must divide into CP={cp}, FSDP={shard}.")
        tokenizer = model.tokenizer
        actual_output = absolute(cfg.job.path_local)
        if not actual_output.is_relative_to(Path(env["IMAGINAIRE_OUTPUT_ROOT"])):
            raise ReproductionError("job fields escape the selected output root; use ordinary relative run names.")
        selected_checkpoint = None
        requested_optimizers = []
        require_asset(get(tokenizer, "vae_pth"), "Wan VAE")
        if experiment.native:
            found = False
            for key in ("teacher_ckpt", "causal_teacher_ckpt", "bidirectional_teacher_ckpt", "fake_score_ckpt", "student_ckpt", "neg_embed_path"):
                if get(model, key):
                    require_asset(get(model, key), key)
                    found = True
            if not found:
                raise ReproductionError("Native rCM asset paths remain unset; pass their existing config overrides with --set.")
        else:
            require_asset(model.pretrained_dcp, "Wan base", dcp=True)
            if model.unconditional_embedding_path:
                require_asset(model.unconditional_embedding_path, "negative embedding")
            fields = get(model, "discriminators", get(model, "matchers", []))
            for index, field in enumerate(fields):
                representor = field["representor"]
                if get(representor, "type") != "latent_dit" and get(representor, "model") is None:
                    require_asset(get(representor, "model_path"), f"representor {index}")
        if action == "train":
            check_output(actual_output)
            if experiment.native:
                check_native_tokenizer(cfg)
            check_data(cfg.dataloader_train, "training", required=True)
            # The trainer instantiates validation loaders even when metrics are disabled.
            check_data(cfg.dataloader_val, "validation")
            callbacks = get(cfg.trainer, "callbacks", {})
            for callback in callbacks.values() if callbacks else ():
                if get(callback, "fixed_prompt") is not None:
                    text = Path(env.get("RCM_WAN_TEXT_ENCODER_DIR") or (
                        Path(env["RCM_DATA_ROOT"]) / "pretrained/wan_base/diffusers/Wan2.1-T2V-1.3B-Diffusers"
                    ))
                    require_asset(text / "tokenizer", "fixed-prompt tokenizer")
                    require_asset(text / "text_encoder", "fixed-prompt text encoder")
            selected_checkpoint = check_training_restore(cfg, model, experiment)
            if getattr(args, "preset", None):
                from recipes.wan14b_f81_gb16 import preset

                resume = absolute(args.resume) if args.resume else None
                preset.verify_sources()
                preset.verify_config(cfg, env["RCM_DATA_ROOT"], resume)
                preset.verify_assets(cfg)
                preset.verify_start(selected_checkpoint, resume)
                if not cpu_only:
                    preset.verify_b300_runtime(torch)
            requested_optimizers = check_optimizer(cfg, model, cpu_only=cpu_only)
        else:
            check_checkpoint(args.checkpoint)
            text = absolute(args.text_model) if args.text_model else Path(env["RCM_DATA_ROOT"]) / "pretrained/wan_base/diffusers/Wan2.1-T2V-1.3B-Diffusers"
            require_asset(text / "tokenizer", "text tokenizer")
            require_asset(text / "text_encoder", "text encoder")
            check_output(absolute(args.sample_output))
        check_output(env["IMAGINAIRE_OUTPUT_ROOT"])
        processes, _ = topology(args)
        if not cpu_only and (not torch.cuda.is_available() or torch.cuda.device_count() < processes):
            raise ReproductionError(f"Need {processes} visible CUDA GPUs on this node; found {torch.cuda.device_count()}.")
        return {"experiment": experiment.identifier, "world_size": world, "cp": cp,
                "job": cfg.job.path, "job_output": str(actual_output),
                "checkpoint_output": str(actual_output / "checkpoints"),
                "selected_checkpoint": selected_checkpoint,
                "generator_ema_beta": get(model, "generator_ema_beta"),
                "requested_optimizers": requested_optimizers,
                "fsdp": shard, "grad_accum": cfg.trainer.grad_accum_iter,
                "global_batch": world // cp * cfg.trainer.grad_accum_iter * get(cfg.dataloader_train, "batch_size", 1),
                "checks": "configuration/assets only; CUDA and fused optimizer backend not certified" if cpu_only else "configuration/assets/optimizer backend/local CUDA count",
                "asset_scope": "local assets, readable DCP metadata and all referenced payload extents; loader verifies tensor contents"}
    except (ImportError, ModuleNotFoundError) as exc:
        raise ReproductionError(f"Missing runtime dependency {exc}; run 'uv sync --locked --extra representors' and use 'uv run --no-sync python reproduce.py ...'.") from exc
    except ReproductionError:
        raise
    except Exception as exc:
        raise ReproductionError(f"{experiment.identifier}: configuration/runtime check failed: {exc}") from exc


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List the 21 public experiment IDs without importing torch.")
    listing.add_argument("--json", action="store_true")
    listing.add_argument("--native", action="store_true", help="Discover native rCM registrations; requires runtime dependencies, no model assets.")
    setup = commands.add_parser("setup", help="Install locked Python dependencies with uv; never model assets.")
    setup.add_argument("--baseline", action="store_true")
    setup.add_argument("--dry-run", action="store_true")
    for name in ("plan", "check", "train", "sample"):
        item = commands.add_parser(name)
        if name in ("plan", "check"):
            item.add_argument("--action", choices=("train", "sample"), default="train")
        selection = item.add_mutually_exclusive_group(required=True)
        selection.add_argument("-e", "--experiment", action="append", nargs="+", metavar="ID")
        if name in ("plan", "check", "train"):
            selection.add_argument("--preset", choices=("wan14b-f81-gb16",), help="Recorded B300 training recipe.")
        selection.add_argument("--all", action="store_true", help="All 21 public recipes, sequentially; excludes native rCM.")
        selection.add_argument("--rcm-experiment", metavar="REGISTERED_NAME")
        item.add_argument("--data-root", type=Path)
        item.add_argument("--output-root", type=Path)
        item.add_argument("--nproc-per-node", type=int)
        item.add_argument("--nnodes", type=int, default=1)
        item.add_argument("--node-rank", type=int)
        item.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR"))
        item.add_argument("--master-port", type=int, default=os.environ.get("MASTER_PORT", "29500"))
        item.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        item.add_argument("--resume", type=Path)
        item.add_argument("--checkpoint", type=Path)
        item.add_argument("--sample-output", type=Path)
        item.add_argument("--sample-cp", type=int)
        item.add_argument("--sample-fsdp", type=int)
        item.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4])
        item.add_argument("--seed", type=int, default=111)
        item.add_argument("--fps", type=int, default=16)
        item.add_argument("--guidance-scale", type=float, default=1.0)
        item.add_argument("--prompt")
        item.add_argument("--text-model", type=Path)
        item.add_argument("--unconditional-embedding", type=Path)
        if name == "check":
            item.add_argument("--cpu-only", action="store_true", help="Check configuration/assets without certifying GPU availability.")
        if name in ("train", "sample"):
            item.add_argument("--dry-run", action="store_true", help="Print commands only; do not import runtime or check assets.")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv if argv is not None else (sys.argv[1:] or ["list"]))
    try:
        if args.command == "list":
            rows = native_catalog() if args.native else catalog()
            if args.json:
                print(json.dumps([row.__dict__ for row in rows], indent=2))
            else:
                for index, row in enumerate(rows, 1):
                    print(f"{index:2}  {row.identifier}")
                print("Native rCM: select explicitly with --rcm-experiment REGISTERED_NAME.")
            return 0
        if args.command == "setup":
            command = ["uv", "sync", "--locked", "--extra", "representors"]
            if args.baseline:
                command += ["--extra", "baseline"]
            print(f"(cd {shlex.quote(str(ROOT))} && {shlex.join(command)})", flush=True)
            if args.dry_run:
                return 0
            if shutil.which("uv") is None:
                raise ReproductionError("uv is not installed; install uv before running setup.")
            return subprocess.run(command, cwd=ROOT, check=False).returncode
        action = getattr(args, "action", args.command)
        if getattr(args, "preset", None):
            from recipes.wan14b_f81_gb16 import preset

            try:
                preset.prepare(args, action)
            except ValueError as exc:
                raise ReproductionError(str(exc)) from exc
        experiments = select_experiments(args)
        if (action == "sample" or args.resume) and len(experiments) != 1:
            raise ReproductionError("Sampling or full --resume requires exactly one experiment.")
        if action == "train" and (args.checkpoint or args.sample_output):
            raise ReproductionError("Use --resume for training restoration; --checkpoint/--sample-output belong to sample.")
        if action == "train" and (
            args.sample_cp is not None or args.sample_fsdp is not None or args.prompt is not None
            or args.text_model is not None or args.unconditional_embedding is not None
            or args.steps != [1, 2, 4] or args.seed != 111 or args.fps != 16 or args.guidance_scale != 1.0
        ):
            raise ReproductionError("Sampling controls require sample or --action sample.")
        env = runtime_environment(args)
        environments = [experiment_environment(env, experiment) for experiment in experiments]
        commands = [build_command(args, experiment, action) for experiment in experiments]
        for experiment, command, selected_env in zip(experiments, commands, environments, strict=True):
            print(f"# {experiment.identifier}\n{printable(command, selected_env)}", flush=True)
        dry = args.command == "plan" or getattr(args, "dry_run", False)
        if dry:
            return 0
        # Validate every selected run before launching the first one.
        for experiment, selected_env in zip(experiments, environments, strict=True):
            result = check_runtime(args, experiment, action, selected_env, cpu_only=getattr(args, "cpu_only", False))
            print(json.dumps(result), flush=True)
        if args.command == "check":
            return 0
        for command, selected_env in zip(commands, environments, strict=True):
            result = subprocess.run(command, cwd=ROOT, env=selected_env, check=False)
            if result.returncode:
                return result.returncode
        return 0
    except (ReproductionError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
