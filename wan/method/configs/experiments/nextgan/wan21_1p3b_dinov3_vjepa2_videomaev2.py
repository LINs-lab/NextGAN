"""Wan2.1 1.3B NextGAN with DINOv3, V-JEPA2 and VideoMAE v2 in checkpoint order."""

from method.configs.builders.nextgan_video import make_combination_config


def make_config():
    return make_combination_config(size="1p3b")
