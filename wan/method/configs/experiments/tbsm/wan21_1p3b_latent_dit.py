"""Wan2.1 1p3b F81 TBSM with three noisy latent-DiT fields."""

from method.configs.builders.tbsm import make_latent_dit_config


def make_config():
    return make_latent_dit_config(size="1p3b")
