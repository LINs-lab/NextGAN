"""Wan2.1 1p3b F81 TBSM with VideoMAE."""

from method.configs.builders.tbsm import make_videomae_config


def make_config():
    return make_videomae_config(size="1p3b")
