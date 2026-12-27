"""Wan2.1 1.3B TBSM with InternVideoNext and DINOv3."""

from method.configs.builders.tbsm import make_encoder_combination_config


def make_config():
    return make_encoder_combination_config(combination="internvideo_next_dinov3")
