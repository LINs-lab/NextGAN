#!/usr/bin/env python3
"""Fail unless an RCM/VBench result directory contains all 16 dimensions."""
from __future__ import annotations

import argparse
import json
import math
import numbers
from pathlib import Path


DIMENSIONS = {
    "subject_consistency", "background_consistency", "temporal_flickering",
    "motion_smoothness", "dynamic_degree", "aesthetic_quality",
    "imaging_quality", "object_class", "multiple_objects", "human_action",
    "color", "spatial_relationship", "scene", "appearance_style",
    "overall_consistency", "temporal_style",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument(
        "--dimensions",
        nargs="+",
        default=sorted(DIMENSIONS),
        choices=sorted(DIMENSIONS),
    )
    args = parser.parse_args()

    found: set[str] = set()
    sources: dict[str, str] = {}
    files = sorted(args.result_dir.glob("*_eval_results.json"))
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise SystemExit(f"Malformed VBench result file {path}: expected object")
        for dimension, payload in data.items():
            if dimension in sources:
                raise SystemExit(
                    f"Duplicate VBench dimension {dimension!r} in {path} and {sources[dimension]}"
                )
            if not isinstance(payload, (list, tuple)) or not payload:
                raise SystemExit(f"Malformed payload for {dimension!r} in {path}")
            score = payload[0]
            if not isinstance(score, numbers.Real) or not math.isfinite(float(score)):
                raise SystemExit(f"Non-finite VBench score for {dimension!r} in {path}: {score!r}")
            sources[dimension] = str(path)
            found.add(dimension)

    expected = set(args.dimensions)
    missing = sorted(expected - found)
    unknown = sorted(found - DIMENSIONS)
    if missing:
        raise SystemExit(
            f"Incomplete VBench results in {args.result_dir}: missing {missing}; "
            f"read {len(files)} result files"
        )
    if unknown:
        print(f"Warning: ignoring unknown dimensions: {unknown}")
    print(f"Validated all {len(expected)} requested VBench dimensions from {len(files)} files")


if __name__ == "__main__":
    main()
