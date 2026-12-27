#!/usr/bin/env python3
"""Validate parameters before resuming a partially generated VBench suite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--nfe", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--guidance-scale", type=float, required=True)
    args = parser.parse_args()

    videos = list(args.videos_dir.glob("*.mp4"))
    manifest_path = args.videos_dir / "manifest.json"
    if not videos and not manifest_path.exists():
        print("Fresh VBench generation directory")
        return
    if not manifest_path.is_file():
        raise SystemExit(
            f"Refusing to resume {len(videos)} videos without manifest: {manifest_path}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "checkpoint": str(args.checkpoint.resolve()),
        "nfe": args.nfe,
        "seed": args.seed,
        "num_samples": args.num_samples,
        "guidance_scale": args.guidance_scale,
        "prompt_file": str(args.prompt_file.resolve()),
    }
    mismatches = {
        key: (manifest.get(key), value)
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        details = ", ".join(
            f"{key}: existing={old!r}, requested={new!r}"
            for key, (old, new) in mismatches.items()
        )
        raise SystemExit(f"Refusing to mix VBench generations in {args.videos_dir}: {details}")
    print(f"Resume manifest validated for {len(videos)} existing videos")


if __name__ == "__main__":
    main()
