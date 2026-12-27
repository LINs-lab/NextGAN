#!/usr/bin/env python3
"""Create a deterministic, dimension-covering VBench calibration subset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=100)
    args = p.parse_args()
    rows = json.loads(args.input.read_text(encoding="utf-8"))
    if args.size < 16 or args.size > len(rows):
        raise ValueError("size must be between 16 and the input row count")
    uncovered = {d for row in rows for d in row.get("dimensions", [])}
    chosen: list[dict] = []
    remaining = list(rows)
    while remaining and (uncovered or len(chosen) < args.size):
        best = max(remaining, key=lambda row: len(set(row.get("dimensions", [])) & uncovered))
        remaining.remove(best)
        chosen.append(best)
        uncovered.difference_update(best.get("dimensions", []))
        if not uncovered and len(chosen) >= args.size:
            break
    chosen.extend(remaining[: args.size - len(chosen)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output} rows={len(chosen)} uncovered={sorted(uncovered)}")


if __name__ == "__main__":
    main()
