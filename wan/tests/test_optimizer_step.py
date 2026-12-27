"""Clipping invariants and synchronization behavior, exercised on CPU."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from method.runtime.optimizer_step import _clip_optimizer_grad_norm_, prepare_optimizer_step


def _parameter(gradient):
    parameter = torch.nn.Parameter(torch.zeros_like(gradient))
    parameter.grad = gradient.clone()
    return parameter


def test_clipping_without_finite_checks_never_reads_a_tensor_on_host():
    parameter = _parameter(torch.tensor([6.0, 8.0]))
    with (
        mock.patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host read")),
        mock.patch("method.runtime.optimizer_step.torch.isfinite", side_effect=AssertionError("unused finite check")),
    ):
        norm = _clip_optimizer_grad_norm_((parameter,), 5.0, error_if_nonfinite=False)
    torch.testing.assert_close(norm, torch.tensor(10.0))
    torch.testing.assert_close(parameter.grad, torch.tensor([3.0, 4.0]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_clipping_mixed_dtypes_preserves_norm_and_common_scale(dtype):
    parameters = (
        _parameter(torch.tensor([3.0, 4.0], dtype=dtype)),
        _parameter(torch.tensor([0.0, 12.0], dtype=torch.float32)),
    )
    before = [p.grad.clone() for p in parameters]
    norm = _clip_optimizer_grad_norm_(parameters, 6.5, error_if_nonfinite=True)
    torch.testing.assert_close(norm, torch.tensor(13.0))
    for p, gradient in zip(parameters, before):
        torch.testing.assert_close(p.grad, gradient * (6.5 / (13.0 + 1e-6)))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_strict_clipping_rejects_nonfinite_gradients(invalid):
    parameter = _parameter(torch.tensor([invalid, 4.0]))
    with pytest.raises(RuntimeError, match="non-finite before clipping"):
        _clip_optimizer_grad_norm_((parameter,), 2.0, error_if_nonfinite=True)


def test_sanitizing_clipping_preserves_finite_entries():
    parameter = _parameter(torch.tensor([float("nan"), float("inf"), -float("inf"), 3.0, 4.0]))
    norm = _clip_optimizer_grad_norm_(
        (parameter,), 2.5, error_if_nonfinite=True, sanitize_nonfinite=True,
    )
    torch.testing.assert_close(norm, torch.tensor(5.0))
    torch.testing.assert_close(parameter.grad, torch.tensor([0.0, 0.0, 0.0, 1.5, 2.0]))


def test_disabled_clipping_skips_parameter_traversal_and_clears_cached_norm():
    class Optimizer:
        _last_grad_norm = torch.tensor(9.0)

        @property
        def param_groups(self):
            raise AssertionError("disabled clipping traversed parameters")

    optimizer = Optimizer()
    scaler = mock.Mock()
    assert prepare_optimizer_step(SimpleNamespace(grad_clip_enabled=False), optimizer, scaler) is None
    assert optimizer._last_grad_norm is None
    scaler.unscale_.assert_not_called()


@pytest.mark.parametrize("sanitize", [False, True])
def test_amp_still_skips_overflow_after_clipping(sanitize):
    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=8.0)
    scaler.scale(parameter.sum() * float("inf")).backward()
    prepare_optimizer_step(
        SimpleNamespace(grad_clip_enabled=True, grad_clip_sanitize_nonfinite=sanitize),
        optimizer, scaler,
    )
    scaler.step(optimizer)
    scaler.update()
    torch.testing.assert_close(parameter, torch.tensor([1.0, 2.0]))
    assert scaler.get_scale() == 4.0


def _sharded_clipping_worker(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        mesh = init_device_mesh("cpu", (2,))
        for mixed in (False, True):
            local = torch.tensor([3.0, 4.0]) * (rank + 1)
            parameter = torch.nn.Parameter(DTensor.from_local(torch.zeros_like(local), mesh, [Shard(0)]))
            parameter.grad = DTensor.from_local(local, mesh, [Shard(0)])
            parameters = (parameter,)
            if mixed:
                replica = _parameter(torch.tensor([6.0, 8.0]))
                parameters += (replica,)
            with mock.patch("method.runtime.optimizer_step.torch.distributed.all_reduce") as reduction:
                _clip_optimizer_grad_norm_(parameters, 2.0, error_if_nonfinite=True)
            reduction.assert_not_called()
            square_sum = parameter.grad.to_local().square().sum()
            dist.all_reduce(square_sum)
            if mixed:
                square_sum += replica.grad.square().sum()
            assert square_sum.sqrt().item() <= 2.0 + 1e-6
    finally:
        dist.destroy_process_group()


def test_two_rank_sharded_and_mixed_clipping_bounds_global_norm(tmp_path):
    mp.spawn(_sharded_clipping_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)
