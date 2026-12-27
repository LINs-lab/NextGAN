"""Verify the public input format for camera-conditioned SolarWM sampling."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_demo_plan import make_plan


class DemoPlanTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.image = self.root / "first.png"
        self.prompt = self.root / "prompt.txt"
        self.camera = self.root / "camera.npy"
        Image.new("RGB", (48, 32)).save(self.image)
        self.prompt.write_text("An alley in the rain.\n", encoding="utf-8")
        self.transforms = np.repeat(np.eye(4)[None], 158, axis=0)

    def build(self):
        make_plan(self.root, self.image, self.prompt, self.camera, 24, 42)

    def test_full_camera_and_input_identity(self):
        np.save(self.camera, self.transforms)
        self.build()
        row, = json.loads((self.root / "plan.json").read_text())
        self.assertEqual((row["input_kind"], row["num_frames"], row["validation_noise_seed"]), ("demo", 158, 42))
        self.assertEqual(row["caption"], "An alley in the rain.")
        for key in ("image", "prompt", "camera"):
            digest = hashlib.sha256((self.root / row[key]).read_bytes()).hexdigest()
            self.assertEqual(digest, row[key + "_sha256"])
        with self.assertRaises(FileExistsError):
            self.build()

    def test_rejects_invalid_trajectory_before_writing(self):
        for invalid in (self.transforms.astype(np.float32), self.transforms[:21], self.transforms[:, :3]):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                np.save(self.camera, invalid)
                with self.assertRaises(ValueError):
                    self.build()
                self.assertFalse((self.root / "plan.json").exists())
