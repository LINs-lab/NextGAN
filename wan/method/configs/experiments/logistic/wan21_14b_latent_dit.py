"""Wan2.1 14B Logistic GAN with paired noisy block7/11/15 latent-DiT fields."""

from method.configs.builders.logistic import make_latent_config


def make_config():
    return make_latent_config(size="14b")
