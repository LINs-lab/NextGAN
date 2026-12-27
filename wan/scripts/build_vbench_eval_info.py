#!/usr/bin/env python3
"""Build the upstream RCM ``vbench_eval_info.json`` for generated videos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=5)
    args = parser.parse_args()
    args.videos_dir = args.videos_dir.resolve()
    args.prompts = args.prompts.resolve()
    rows = json.loads(args.prompts.read_text())
    output = []
    missing = []
    for row in rows:
        prompt = row["prompt"]
        stem = prompt.replace("/", "-").replace("\n", " ")
        videos = [args.videos_dir / f"{stem}-{i}.mp4" for i in range(args.num_samples)]
        missing.extend(str(path) for path in videos if not path.is_file() or path.stat().st_size == 0)
        entry = {"prompt_en": prompt, "dimension": row["dimensions"], "video_list": [str(path) for path in videos]}
        if "auxiliary_info" in row:
            entry["auxiliary_info"] = row["auxiliary_info"]
        output.append(entry)
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} VBench videos; first: {missing[0]}")
    path = args.videos_dir / "vbench_eval_info.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(path)


if __name__ == "__main__":
    main()
