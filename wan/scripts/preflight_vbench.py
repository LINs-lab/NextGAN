#!/usr/bin/env python3
"""Check that VBench can run fully offline on a compute node."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
from pathlib import Path
import torch


MODULES = (
    "cv2", "decord", "clip", "pyiqa", "lvis", "fairscale", "detectron2",
    "sklearn", "skimage", "omegaconf",
)
WEIGHTS = (
    "clip_model/ViT-B-32.pt",
    "clip_model/ViT-L-14.pt",
    "umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth",
    "amt_model/amt-s.pth",
    "raft_model/models/raft-things.pth",
    "dino_model/dino_vitbase16_pretrain.pth",
    "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth",
    "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth",
    "grit_model/grit_b_densecap_objectdet.pth",
    "caption_model/tag2text_swin_14m.pth",
    "ViCLIP/ViClip-InternVid-10M-FLT.pth",
    "ViCLIP/bpe_simple_vocab_16e6.txt.gz",
    "bert-base-uncased/config.json",
    "bert-base-uncased/pytorch_model.bin",
    "bert-base-uncased/vocab.txt",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()

    problems = []
    for name in MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:
            problems.append(f"Python module {name}: {exc}")

    expected_versions = {
        "numpy": ">=1.26,<2",
        "timm": ">=1.0,<=1.0.12",
    }
    for package, specifier in expected_versions.items():
        try:
            version = importlib.metadata.version(package)
            from packaging.specifiers import SpecifierSet
            if version not in SpecifierSet(specifier):
                problems.append(
                    f"incompatible {package} version {version}; expected {specifier}"
                )
        except Exception as exc:
            problems.append(f"Python package {package}: {exc}")

    for relative in WEIGHTS:
        path = args.cache_dir / relative
        if not path.is_file() or path.stat().st_size == 0:
            problems.append(f"missing weight: {path}")

    # Catch truncated downloads before a compute job starts. These files are
    # regular PyTorch checkpoints (the two CLIP .pt files are TorchScript and
    # are validated by clip.load during evaluation).
    torch_weights = [p for p in WEIGHTS if Path(p).suffix in {".pth", ".bin"}]
    for relative in torch_weights:
        path = args.cache_dir / relative
        if not path.is_file() or path.stat().st_size == 0:
            continue
        try:
            torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            problems.append(f"unreadable weight {path}: {exc}")

    dino_repo = args.cache_dir / "dino_model/facebookresearch_dino_main/hubconf.py"
    if not dino_repo.is_file():
        problems.append(f"missing local DINO repository: {dino_repo.parent}")

    if problems:
        raise SystemExit(
            "VBench offline preflight failed. Prepare the shared cache in a machine with network access first:\n"
            + "\n".join(f"- {problem}" for problem in problems)
        )
    print(f"VBench offline preflight passed: {args.cache_dir}")


if __name__ == "__main__":
    main()
