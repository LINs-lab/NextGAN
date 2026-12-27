"""Wan2.1 1.3B NextGAN with three latent-DiT fields and size-specific spatial pooling."""

from method.configs.builders.nextgan_latent import make_latent_config


def make_config():
    return make_latent_config(size="1p3b")
