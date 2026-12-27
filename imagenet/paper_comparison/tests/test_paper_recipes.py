"""Exercise the legacy step dispatch and the mapping from recipes to FID curves."""
import csv
import re
import sys
import unittest
from pathlib import Path

import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
from methods.gan_ref import GAN


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(2, 2, dtype=torch.float64)

    def forward(self, x, labels, time):
        return self.backbone(x)

    def to_image(self, x):
        return x


class Tracker(nn.Module):
    def __init__(self, vector):
        super().__init__()
        self.output_mode = "field" if vector else "potential"
        self.projection = nn.Linear(2, 2, dtype=torch.float64)

    def forward(self, labels, tokens, time):
        values = self.projection(tokens)
        return values if self.output_mode == "field" else values.sin().flatten(1).sum(1)


class Head(nn.Module):
    loss_weight = 1.0

    def __init__(self, vector):
        super().__init__()
        self.tracker = Tracker(vector)

    def _feature_tokens(self, image, requires_grad):
        return image if requires_grad else image.detach()

    def _normalize(self, tokens, update_stats):
        return tokens


class PaperRecipeTest(unittest.TestCase):
    def test_published_steps_and_critic_schedule(self):
        with (ROOT / "fid.csv").open() as stream:
            scores = list(csv.DictReader(stream))
        self.assertEqual(len(scores), 160)
        for path in sorted((ROOT / "configs").glob("*.yaml")):
            with self.subTest(arm=path.stem):
                config = yaml.safe_load(path.read_text())
                trainer = config["method"]["params"]["trainer"]
                rows = [r for r in scores if r["arm"] == path.stem]
                self.assertEqual([int(r["step"]) for r in rows], list(range(2500, 100001, 2500)))
                self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", r["checkpoint_sha256"]) for r in rows))
                torch.manual_seed(42)
                model = GAN(Generator(), [Head(path.stem.startswith("vector"))], **trainer)
                original = model.generator.backbone.weight.detach().clone()
                losses = model.step(torch.randn(3, 4, 2, dtype=torch.float64), torch.tensor([1, 0, 2]))
                self.assertTrue(all(torch.isfinite(loss) for loss in losses.values()))
                self.assertFalse(torch.equal(model.generator.backbone.weight, original))
                for optimizer, count in [(model.generator_optimizer, 1), (model.tracker_optimizer, trainer["critic_steps"])]:
                    self.assertTrue(optimizer.state)
                    self.assertTrue(all(int(s["step"]) == count for s in optimizer.state.values()))
