"""Check assets, train one comparison arm, or evaluate its native EMA checkpoint."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
sys.path.insert(0, str(RUNTIME))
from config_utils import load_config


def require(path, directory=False):
    path = Path(path)
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "eval"))
    parser.add_argument("arm", choices=sorted(p.stem for p in (HERE / "configs").glob("*.yaml")))
    parser.add_argument("--checkpoint", type=Path, help="EMA checkpoint for eval (default G100000)")
    args = parser.parse_args()
    if args.checkpoint and args.action != "eval":
        parser.error("--checkpoint is an eval option")
    for key in ("PAPER_RUNS", "PAPER_LATENTS", "PAPER_INIT", "PAPER_VAE", "PAPER_STATS",
                "DM_MODEL_ZOO", "DM_DATA_ZOO", "DM_FID_STATS_DIR", "DM_INCEPTION_CKPT"):
        if key in os.environ:
            os.environ[key] = str(Path(os.environ[key]).expanduser().resolve())
    config = HERE / "configs" / f"{args.arm}.yaml"
    cfg = load_config(config)
    run = Path(cfg["experiment"]["save_dir"])
    require(cfg["latent"]["decoder_path"], directory=True)
    require(Path(cfg["latent"]["decoder_path"]) / "config.json")
    require(cfg["latent"]["stat_path"])
    for head in cfg["method"]["params"]["discriminators"]:
        rep = head["representor"]
        require(rep["ckpt_path"], directory=rep["arch"] == "siglip2_b")
    if args.action in ("check", "train"):
        require(cfg["experiment"]["init_weights"])
        latents = require(cfg["data"]["data_dir"], directory=True)
        if not any(latents.glob("*.safetensors")):
            raise FileNotFoundError(f"Missing VA-VAE latent shards in {latents}")
    if args.action in ("check", "eval"):
        stats = Path(os.environ["DM_FID_STATS_DIR"]) if "DM_FID_STATS_DIR" in os.environ else Path(os.environ["DM_DATA_ZOO"]) / "fid_stats"
        for name in ("guided_diffusion_stats.npz", "jit_in256_stats.npz"):
            require(stats / name)
        inception = Path(os.environ["DM_MODEL_ZOO"]) / "hub/checkpoints/weights-inception-2015-12-05-6726825d.pth"
        require(os.environ.get("DM_INCEPTION_CKPT", inception))
    if args.action == "check":
        print(f"{args.arm}: training and FID asset paths present")
        return
    launch = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8"]
    if args.action == "train":
        run.mkdir(parents=True, exist_ok=False)
        entry = ["main.py", "--config", str(config)]
    else:
        checkpoint = require(args.checkpoint or cfg["evaluation"]["checkpoint"]).resolve()
        entry = ["--module", "metrics.eval", str(config), "--checkpoint", str(checkpoint)]
    subprocess.run(launch + entry, cwd=RUNTIME, check=True)


if __name__ == "__main__":
    main()
