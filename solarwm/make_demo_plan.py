"""Index a first image, a UTF-8 prompt and a full camera-to-world track."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def make_plan(root, image, prompt, camera, fps, seed):
    root = root.resolve()
    inputs = {"image": image.resolve(), "prompt": prompt.resolve(), "camera": camera.resolve()}
    row = {"key": "sample", "dataset": "demo", "input_kind": "demo",
           "height": 768, "width": 1344, "fps": fps, "validation_noise_seed": seed}
    for field, path in inputs.items():
        row[field] = path.relative_to(root).as_posix()
        row[field + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(image) as first_frame:
        first_frame.verify()
    trajectory = np.load(camera, allow_pickle=False)
    if (trajectory.dtype != np.float64 or trajectory.ndim != 3 or trajectory.shape[1:] != (4, 4)
            or len(trajectory) < 22 or not np.isfinite(trajectory).all()):
        raise ValueError("Expected at least 22 finite float64 camera-to-world matrices of shape (4, 4)")
    if not np.allclose(trajectory[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Camera matrices must have a homogeneous last row [0, 0, 0, 1]")
    row["num_frames"] = len(trajectory)
    row["caption"] = prompt.read_text(encoding="utf-8").strip()
    if not row["caption"] or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Provide a nonempty prompt and a positive, finite frame rate")
    with (root / "plan.json").open("x", encoding="utf-8") as out:
        json.dump([row], out, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "image", "prompt", "camera"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    make_plan(**vars(args))
