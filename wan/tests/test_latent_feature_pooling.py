"""Latent pooling preserves field order, CP locality and input gradients."""

import pytest
import torch

from method.runtime.latent_features import pool_latent_features, pooled_token_grid


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_non_square_pool_matches_hand_computed_regions_and_gradients(dtype):
    first = torch.arange(48, dtype=dtype).reshape(1, 48, 1).requires_grad_()
    source = torch.arange(192, dtype=dtype).reshape(1, 48, 4).requires_grad_()
    second = source[:, :, ::2]  # Noncontiguous tokens with a different channel count.
    values, grids = pool_latent_features(
        (first, second), ((2, 4, 6), (2, 4, 6)), (2, 3)
    )
    means = first.new_tensor([4, 7, 16, 19, 28, 31, 40, 43]).reshape(1, 8, 1)
    torch.testing.assert_close(values[0], means, rtol=0, atol=0)
    torch.testing.assert_close(
        values[1], torch.cat((4 * means, 4 * means + 2), dim=-1), rtol=0, atol=0
    )
    assert grids == ((2, 2, 2), (2, 2, 2))
    sum(value.sum() for value in values).backward()
    torch.testing.assert_close(first.grad, torch.full_like(first, 1 / 6))
    expected = torch.zeros_like(source)
    expected[:, :, ::2] = 1 / 6
    torch.testing.assert_close(source.grad, expected)


def test_identity_pool_preserves_cp_local_views_but_full_grid_path_rejects_them():
    source = torch.arange(48.0).reshape(1, 8, 6).requires_grad_()
    local = source[:, :3, ::2]
    features, grids = (local,), ((2, 2, 2),)
    result, result_grids = pool_latent_features(
        features, grids, [1, 1], require_full_grid=False
    )
    assert result is features and result_grids is grids
    result[0].sum().backward()
    expected = torch.zeros_like(source)
    expected[:, :3, ::2] = 1
    torch.testing.assert_close(source.grad, expected)
    with pytest.raises(ValueError, match="gathered full"):
        pool_latent_features(features, grids, (1, 1))


@pytest.mark.parametrize("require_full_grid", [False, True])
def test_mismatched_field_count_is_rejected_instead_of_dropping_a_field(
    require_full_grid,
):
    field = torch.zeros(1, 8, 2)
    with pytest.raises(ValueError, match="same length"):
        pool_latent_features(
            (field, field),
            ((2, 2, 2),),
            (1, 1),
            require_full_grid=require_full_grid,
        )


@pytest.mark.parametrize("pool", [(0, 2), (True, 1), (1.5, 2), (1,), (1, 1, 1), None])
def test_invalid_pool_is_rejected_even_on_the_identity_or_empty_path(pool):
    with pytest.raises(ValueError, match="two positive integers"):
        pool_latent_features((), (), pool, require_full_grid=False)


@pytest.mark.parametrize("grid", [(1, 3, 4), (1, 0, 4), (True, 4, 4), (1, 4), None])
def test_invalid_or_nondivisible_grid_is_rejected(grid):
    with pytest.raises(ValueError, match="token grid"):
        pooled_token_grid(grid, (2, 2))
