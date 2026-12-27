"""1.3B NextGAN2 with clean InternVideoNext and DINOv3 video features."""

from method.configs.builders.nextgan2 import make_video_combination_config


def make_config():
    return make_video_combination_config(combination="internvideo_next_dinov3")
