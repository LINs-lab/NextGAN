"""Wan2.1 14B Logistic GAN with InternVideoNext and DINOv3."""

from method.configs.builders.logistic_combinations import make_logistic_combination_config
from method.configs.builders.representors import (
    make_internvideo_next_dinov3_discriminators,
)


def make_config():
    return make_logistic_combination_config(
        size="14b",
        job_name="gan_wan21_14b_logistic_4n32g_internvideo_next_dinov3-adversarial",
        discriminators=make_internvideo_next_dinov3_discriminators(),
    )
