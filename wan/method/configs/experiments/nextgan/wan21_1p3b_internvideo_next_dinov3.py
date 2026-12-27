"""Wan2.1 1.3B NextGAN with InternVideoNext then DINOv3."""

from method.configs.builders.nextgan_video import make_combination_config


def make_config():
    return make_combination_config(size="1p3b", combination="internvideo_next_dinov3")
