"""Train, resume or sample H3 FL2VA with the public Diffusers and PyTorch runtimes."""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "train", "sample"))
    parser.add_argument("--model", type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--asset-root", type=Path, help="external mixed-source data and index plan")
    sources.add_argument("--cache", type=Path, help="your FL2VA cache")
    parser.add_argument("--manifest", type=Path, help="input JSONL for prepare")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path, help="complete checkpoint written by this entry")
    parser.add_argument("--steps", type=int, default=10000, help="absolute final generator step")
    parser.add_argument(
        "--single-gpu-check",
        action="store_true",
        help="run the 1- or 2-update integration check with a global batch of one",
    )
    args = parser.parse_args()
    recipe = json.loads((ROOT / "recipe.json").read_bytes())
    if args.action == "prepare":
        if not args.manifest or args.cache is None:
            parser.error("prepare requires --manifest and --cache")
        from fl2va.encode import prepare

        prepare(args)
        return
    if args.action == "sample" and args.resume is None:
        parser.error("sample requires --resume")
    if args.action != "check" and args.output is None:
        parser.error("train and sample require --output")
    from fl2va.data import TrainingData, digest

    if args.asset_root is not None:
        # Keep dataset selectors separate from the portable training hyperparameters.
        inputs = json.loads((args.asset_root / "sources.json").read_bytes())
        for key in ("sources", "validation_sources", "source_bindings"):
            recipe[key] = inputs[key]
    world = 1 if args.single_gpu_check else recipe["world_size"]
    if args.single_gpu_check and args.action == "train" and args.steps not in (1, 2):
        parser.error("--single-gpu-check train requires --steps 1 or 2")
    data = TrainingData(recipe, args.cache, args.asset_root, world)
    model_index = args.model / "transformer/diffusion_pytorch_model.safetensors.index.json"
    identity = dict(
        model=digest(model_index),
        config=digest(args.model / "transformer/config.json"),
        recipe=digest(ROOT / "recipe.json"),
        caches=data.identity,
        schema=1,
        sample_order=digest(args.asset_root / "reference_order.npz") if args.asset_root else "randperm-v1",
    )
    if args.asset_root is not None:
        identity["source_selection"] = digest(args.asset_root / "sources.json")
    expected = (
        "ac30a3b58963f2e735d493475fbb81853a5735ec947619648b3e045acda6783e",
        "74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae",
    )
    if (identity["model"], identity["config"]) != expected:
        parser.error(f"Use the MiniMax-H3 snapshot at {recipe['model_revision']}")
    for filename in set(json.loads(model_index.read_bytes())["weight_map"].values()):
        if not (model_index.parent / filename).is_file():
            parser.error(f"Missing transformer shard: {filename}")
    if args.action == "check":
        for name, batch in data.demos("cpu"):
            print(
                json.dumps(
                    dict(
                        source=name,
                        sample=batch["sample_id"],
                        video=list(batch["target_video_rows"].shape),
                        audio=list(batch["target_audio_rows"].shape),
                    )
                ),
                flush=True,
            )
        return
    import torch
    import torch.distributed as dist

    from fl2va.engine import load_model, train

    if int(os.environ.get("WORLD_SIZE", 0)) != world:
        parser.error(f"Launch with torchrun and {world} GPU processes")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("The FL2VA B300 recipe requires sm_103")
    dist.init_process_group("nccl", device_id=device)
    try:
        model = load_model(args.model, recipe, device)
        if args.action == "train":
            train(args, model, data, identity, device)
        else:
            from fl2va.sample import sample
            from fl2va.state import State, restore

            restore(args.resume, State(model, model.optimizers(), model.ema), identity)
            for name, demo in data.demos(device):
                sample(model, args.model, demo, args.output / (name + ".mp4"), device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
