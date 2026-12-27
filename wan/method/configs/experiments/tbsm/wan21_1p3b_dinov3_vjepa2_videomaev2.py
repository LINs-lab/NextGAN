"""Wan2.1 1.3B TBSM with DINOv3, V-JEPA2 and VideoMAE v2."""

from method.configs.builders.tbsm import make_encoder_combination_config


def make_config():
    return make_encoder_combination_config(combination="dinov3_vjepa2_videomaev2")
