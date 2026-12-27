"""Wan2.1 1.3B F81 Logistic GAN with InternVideoNext and DINOv3."""

from method.configs.builders.logistic_combinations import make_logistic_combination_config
from method.configs.builders.representors import (
    make_internvideo_next_dinov3_discriminators,
)


def make_config():
    return make_logistic_combination_config(
        size="1p3b",
        job_name="gan_logistic_f81_250k_480x832_4n32g_internvideo_next_dinov3_streaming_acc4-adversarial",
        discriminators=make_internvideo_next_dinov3_discriminators(),
    )
