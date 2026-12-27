#!/usr/bin/env python3
"""Score generated videos with the prepared VBench evaluator."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--videos-dir", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--dimensions", default="all")
    p.add_argument("--num-gpus", type=int, default=8)
    p.add_argument("--prompt-file", type=Path, required=True)
    p.add_argument("--num-samples", type=int, default=5)
    args = p.parse_args()
    if not (ROOT / "third_party/vbench/vbench/launch/evaluate.py").is_file():
        p.error("Prepare the evaluator first with python scripts/prepare_vbench.py")
    args.videos_dir = args.videos_dir.resolve()
    args.results_dir = args.results_dir.resolve()
    args.prompt_file = args.prompt_file.resolve()
    if list(args.results_dir.glob("*_eval_results.json")):
        raise SystemExit(f"Refusing to mix VBench runs in non-empty result directory: {args.results_dir}")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(os.environ.get("VBENCH_CACHE_DIR", ROOT / "runs/vbench/vbench_cache"))
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/preflight_vbench.py"),
         "--cache-dir", str(cache_dir)],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/build_vbench_eval_info.py"),
         "--videos-dir", str(args.videos_dir), "--prompts", str(args.prompt_file),
         "--num-samples", str(args.num_samples)],
        check=True,
    )
    rows = json.loads(args.prompt_file.read_text())
    available = sorted({d for row in rows for d in row.get("dimensions", row.get("dimension", []))})
    selected = available if args.dimensions == "all" else args.dimensions.replace(",", " ").split()
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(args.num_gpus),
           str(ROOT / "third_party/vbench/vbench/launch/evaluate.py"), "--videos_path", str(args.videos_dir),
           "--output_path", str(args.results_dir), "--full_json_dir", str(args.videos_dir / "vbench_eval_info.json"),
           "--dimension", *selected, "--load_ckpt_from_local", "True", "--mode", "vbench_standard"]
    env = os.environ.copy()
    env["VBENCH_CACHE_DIR"] = str(cache_dir)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    vbench_root = str(ROOT / "third_party/vbench")
    env["PYTHONPATH"] = vbench_root + os.pathsep + str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/validate_vbench_results.py"),
         "--result-dir", str(args.results_dir), "--dimensions", *selected],
        check=True,
    )


if __name__ == "__main__":
    main()
