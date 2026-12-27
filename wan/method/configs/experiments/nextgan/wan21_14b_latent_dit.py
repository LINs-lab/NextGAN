"""Wan2.1 14B NextGAN with three latent-DiT fields and 2×2 spatial pooling."""

from method.configs.builders.nextgan_latent import make_latent_config


def make_config():
    return make_latent_config(size="14b")
