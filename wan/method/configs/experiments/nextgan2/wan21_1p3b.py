"""F81 1p3b shared: shared time and the same Gaussian at both endpoints."""

from method.configs.builders.nextgan2 import make_config as build_config


def make_config():
    cfg = build_config(size="1p3b")
    return cfg
