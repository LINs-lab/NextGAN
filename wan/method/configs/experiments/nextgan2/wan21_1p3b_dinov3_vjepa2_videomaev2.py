"""1.3B NextGAN2 with clean DINOv3, V-JEPA2 and VideoMAE v2 video features."""

from method.configs.builders.nextgan2 import make_video_combination_config


def make_config():
    return make_video_combination_config(combination="dinov3_vjepa2_videomaev2")
