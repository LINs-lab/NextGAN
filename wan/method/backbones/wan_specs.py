"""Shared Wan2.1 architecture specifications.

Keep these as plain dictionaries so configuration and inference code can
consume them without importing or constructing a model.
"""

from __future__ import annotations


WAN2PT1_1P3B_ARGS = {
    "dim": 1536,
    "eps": 1e-6,
    "ffn_dim": 8960,
    "freq_dim": 256,
    "in_dim": 16,
    "num_heads": 12,
    "num_layers": 30,
    "out_dim": 16,
    "text_len": 512,
}

WAN2PT1_14B_ARGS = {
    "dim": 5120,
    "eps": 1e-6,
    "ffn_dim": 13824,
    "freq_dim": 256,
    "in_dim": 16,
    "num_heads": 40,
    "num_layers": 40,
    "out_dim": 16,
    "text_len": 512,
}
