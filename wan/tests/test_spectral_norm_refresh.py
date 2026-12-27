"""Direct SN refresh must preserve the former full-forward GM update."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from method.objectives.tracker import (
    RecomputeNextGANFunction,
    TextConditionedEnergyTracker,
    _freeze_spectral_norm_updates,
)


def test_cached_sn_layers_preserve_nested_flags_and_checkpoint_keys():
    tracker = TextConditionedEnergyTracker(
        text_dim=6, feat_dim=4, hidden_dim=8, depth=1, num_heads=2, compute_dtype="float32",
    )
    keys = tuple(tracker.state_dict())
    tracker.spatial_blocks[0].qkv.eval()
    flags = [layer.training for layer in tracker.modules()]
    tracker.refresh_spectral_norm()
    with patch.object(tracker, "modules", side_effect=AssertionError("repeated traversal")):
        with _freeze_spectral_norm_updates(tracker):
            assert all(not layer.training for layer in tracker._spectral_norm_layers())
            with _freeze_spectral_norm_updates(tracker):
                tracker.refresh_spectral_norm()
            assert all(not layer.training for layer in tracker._spectral_norm_layers())
    assert flags == [layer.training for layer in tracker.modules()]
    assert tuple(tracker.state_dict()) == keys


def test_sn_cache_rebuild_after_module_replacement_and_deepcopy():
    tracker = TextConditionedEnergyTracker(
        text_dim=6, feat_dim=4, hidden_dim=8, depth=1, num_heads=2, compute_dtype="float32",
    )
    tracker.refresh_spectral_norm()
    # SN stores non-leaf normalized weights after refresh. Put it in the same
    # detached-weight state used by existing checkpoint/deepcopy callers.
    for layer in tracker._spectral_norm_layers():
        layer.weight = layer.weight.detach()
    duplicate = copy.deepcopy(tracker)
    assert not set(tracker._spectral_norm_layers()) & set(duplicate._spectral_norm_layers())
    old = duplicate.potential_head[0]
    replacement = torch.nn.utils.spectral_norm(torch.nn.Linear(4, 8, bias=False))
    duplicate.potential_head[0] = replacement
    duplicate.clear_spectral_norm_cache()
    assert replacement in duplicate._spectral_norm_layers()
    assert old not in duplicate._spectral_norm_layers()


@pytest.mark.parametrize("device,dtype", [("cpu", "float32"), ("cuda", "bf16")])
@pytest.mark.parametrize("mode", ["train", "eval", "mixed"])
def test_refresh_preserves_state_loss_and_second_order_gradients(device, dtype, mode):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA test requires a CUDA environment")
    torch.manual_seed(319)
    reference = TextConditionedEnergyTracker(
        text_dim=6, feat_dim=4, hidden_dim=8, depth=2, num_heads=2,
        compute_dtype=dtype, force_math_attention=True, energy_reduction="sum",
    ).to(device)
    with torch.no_grad():
        reference.out_proj.weight.normal_(std=0.1)
    reference.train(mode != "eval")
    if mode == "mixed":
        reference.spatial_blocks[0].qkv.eval()
    fast = copy.deepcopy(reference)
    optimizers = [torch.optim.SGD(t.parameters(), lr=1e-3) for t in (reference, fast)]

    for _ in range(3):
        query = torch.randn(2, 7, 4, device=device)
        target = torch.randn_like(query)
        text = torch.randn(2, 3, 6, device=device)
        time = torch.rand(2, device=device)
        mask = torch.tensor([[True, True, False], [True, False, False]], device=device)
        grid = (1, 1, 7)
        with torch.no_grad():
            reference(text, query, time, mask, token_grid_shape=grid)
        rng_before = torch.get_rng_state().clone()
        cuda_rng_before = torch.cuda.get_rng_state() if device == "cuda" else None
        flags = [layer.training for layer in fast.modules()]
        with patch.object(fast, "_encode_tokens", side_effect=AssertionError("token forward during refresh")):
            fast.refresh_spectral_norm()
        assert flags == [layer.training for layer in fast.modules()]
        torch.testing.assert_close(torch.get_rng_state(), rng_before, rtol=0, atol=0)
        if cuda_rng_before is not None:
            torch.testing.assert_close(torch.cuda.get_rng_state(), cuda_rng_before, rtol=0, atol=0)
        # Compare normalized weights as well as persistent u/v buffers and keys.
        torch.testing.assert_close(fast.state_dict(), reference.state_dict(), rtol=0, atol=0)
        for actual, expected in zip(fast.modules(), reference.modules(), strict=True):
            if hasattr(actual, "weight_u"):
                torch.testing.assert_close(actual.weight, expected.weight, rtol=0, atol=0)

        losses = []
        for tracker, optimizer in zip((reference, fast), optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            discriminator = SimpleNamespace(
                tracker=tracker,
                energy=lambda x, c, t, m, *, token_grid_shape: tracker(
                    c, x, t, m, token_grid_shape=token_grid_shape
                ),
            )
            before = {k: v.clone() for k, v in tracker.named_buffers()}
            loss = RecomputeNextGANFunction.apply(
                target, query, text, time, mask, discriminator, grid,
                *tuple(tracker.parameters()),
            ).mean()
            loss.backward()
            losses.append(loss.detach())
            torch.testing.assert_close(dict(tracker.named_buffers()), before, rtol=0, atol=0)
        torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
        for actual, expected in zip(fast.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)
        for optimizer in optimizers:
            optimizer.step()
