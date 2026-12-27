"""Wan2.1 14B Logistic GAN with DINOv3, V-JEPA2 and VideoMAE v2."""

from method.configs.builders.logistic_combinations import make_logistic_combination_config
from method.configs.builders.representors import (
    make_dinov3_vjepa2_videomaev2_discriminators,
)


def make_config():
    return make_logistic_combination_config(
        size="14b",
        job_name="logistic-14b-dinov3-vjepa2-videomaev2",
        discriminators=make_dinov3_vjepa2_videomaev2_discriminators(),
    )
