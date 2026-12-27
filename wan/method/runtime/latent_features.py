"""Shared spatial pooling for latent-DiT token fields."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def validate_spatial_pool(spatial_pool: Sequence[int]) -> tuple[int, int]:
    """Return a two-axis pool without coercing bools or fractional sizes."""
    try:
        pool = tuple(spatial_pool)
    except TypeError as exc:
        raise ValueError(
            "latent_feature_spatial_pool must contain two positive integers"
        ) from exc
    if len(pool) != 2 or any(
        isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in pool
    ):
        raise ValueError(
            "latent_feature_spatial_pool must contain two positive integers"
        )
    return pool


def pooled_token_grid(
    token_grid: Sequence[int], spatial_pool: Sequence[int]
) -> tuple[int, int, int]:
    """Preserve time and divide the two spatial token axes exactly."""
    pool_h, pool_w = validate_spatial_pool(spatial_pool)
    try:
        grid = tuple(token_grid)
    except TypeError as exc:
        raise ValueError(
            "latent token grid must contain three positive integers"
        ) from exc
    if len(grid) != 3 or any(
        isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in grid
    ):
        raise ValueError("latent token grid must contain three positive integers")
    time, height, width = grid
    if height % pool_h or width % pool_w:
        raise ValueError(
            f"latent token grid {grid} must be divisible by spatial pool {(pool_h, pool_w)}"
        )
    return time, height // pool_h, width // pool_w


def pool_latent_features(
    features: tuple[torch.Tensor, ...],
    token_grids: tuple[tuple[int, int, int], ...],
    spatial_pool: Sequence[int],
    *,
    require_full_grid: bool = True,
) -> tuple[tuple[torch.Tensor, ...], tuple[tuple[int, int, int], ...]]:
    """Pool gathered fields; GAN's identity pool also accepts CP-local tokens.

    TBSM requests complete grids even for pool1. GAN can skip gathering for
    pool1 and must retain its original tensors and local input gradients.
    """
    pool_h, pool_w = validate_spatial_pool(spatial_pool)
    if len(features) != len(token_grids):
        raise ValueError(
            "latent feature fields and token grids must have the same length"
        )
    grids = tuple(pooled_token_grid(grid, (pool_h, pool_w)) for grid in token_grids)
    if (pool_h, pool_w) == (1, 1) and not require_full_grid:
        return features, token_grids

    pooled = []
    for value, (time, height, width) in zip(features, token_grids):
        if value.ndim != 3 or value.shape[1] != time * height * width:
            raise ValueError(
                "latent feature pooling requires gathered full latent token grids"
            )
        x = value.reshape(value.shape[0], time, height, width, value.shape[2])
        x = F.avg_pool3d(
            x.permute(0, 4, 1, 2, 3),
            kernel_size=(1, pool_h, pool_w),
            stride=(1, pool_h, pool_w),
        )
        pooled.append(
            x.permute(0, 2, 3, 4, 1).reshape(value.shape[0], -1, value.shape[2])
        )
    return tuple(pooled), grids
