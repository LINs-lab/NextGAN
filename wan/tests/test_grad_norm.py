"""Public-API clipping preserves global DTensor norms and caller contracts."""

import copy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from method.runtime.grad_norm import clip_grad_norm_


def _parameters():
    parameters = [nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2))]
    parameters[0].grad = torch.tensor([3.0, 4.0])
    parameters[1].grad = torch.tensor([0.0, 12.0])
    return parameters


@pytest.mark.parametrize("foreach", [None, False, True])
@pytest.mark.parametrize("norm_type,expected", [(1.0, 19.0), (2.0, 13.0), (float("inf"), 12.0)])
def test_public_clipping_matches_global_vector_norm_and_in_place_scaling(
    foreach, norm_type, expected,
):
    parameters = _parameters()
    original = [parameter.grad.clone() for parameter in parameters]
    parameters.append(nn.Parameter(torch.zeros(2)))  # No gradient is ignored.
    norm = clip_grad_norm_(parameters, 5.0, norm_type, foreach=foreach)
    torch.testing.assert_close(norm, torch.tensor(expected), rtol=0, atol=0)
    coefficient = 5.0 / (norm + 1.0e-6)
    for parameter, gradient in zip(parameters, original, strict=False):
        torch.testing.assert_close(parameter.grad, gradient * coefficient, rtol=0, atol=0)
    assert parameters[-1].grad is None


@pytest.mark.parametrize("container", [list, tuple, iter])
def test_parameter_iterables_are_materialized_before_the_clipping_pass(container):
    parameters = _parameters()
    norm = clip_grad_norm_(container(parameters), 5.0)
    torch.testing.assert_close(norm, torch.tensor(13.0), rtol=0, atol=0)
    actual = torch.cat([parameter.grad for parameter in parameters]).norm()
    assert actual <= 5.0 and actual > 4.99


def test_single_parameter_and_empty_iterables_follow_the_public_api():
    parameter = _parameters()[0]
    torch.testing.assert_close(clip_grad_norm_(parameter, 2.0), torch.tensor(5.0))
    assert parameter.grad.norm() <= 2.0
    torch.testing.assert_close(clip_grad_norm_([], 2.0), torch.tensor(0.0))
    untrained = nn.Parameter(torch.zeros(2))
    torch.testing.assert_close(clip_grad_norm_([untrained], 2.0), torch.tensor(0.0))
    assert untrained.grad is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("error_if_nonfinite", [False, True])
def test_nonfinite_behavior_matches_pytorch_without_mutating_before_an_error(
    value, error_if_nonfinite,
):
    actual = _parameters()
    actual[0].grad[0] = value
    expected = copy.deepcopy(actual)
    # deepcopy(Parameter) intentionally does not retain .grad.
    for target, source in zip(expected, actual, strict=True):
        target.grad = source.grad.clone()
    if error_if_nonfinite:
        before = [parameter.grad.clone() for parameter in actual]
        with pytest.raises(RuntimeError, match="non-finite"):
            clip_grad_norm_(actual, 2.0, error_if_nonfinite=True)
        for parameter, gradient in zip(actual, before, strict=True):
            torch.testing.assert_close(parameter.grad, gradient, equal_nan=True)
    else:
        norm = clip_grad_norm_(actual, 2.0)
        reference = torch.nn.utils.clip_grad_norm_(expected, 2.0)
        torch.testing.assert_close(norm, reference, rtol=0, atol=0, equal_nan=True)
        for parameter, target in zip(actual, expected, strict=True):
            torch.testing.assert_close(parameter.grad, target.grad, rtol=0, atol=0, equal_nan=True)


def _distributed_clipping(rank, output):
    output = Path(output)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2,
        init_method=(output / "rendezvous").as_uri(), timeout=timedelta(seconds=30),
    )
    mesh = init_device_mesh("cpu", (2,))
    gradients = [
        torch.tensor([[3.0, 4.0], [12.0, 0.0]], dtype=torch.float64),
        torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64),
    ]
    try:
        for placement in (Shard(0), Replicate()):
            for norm_type in (1.0, 2.0, float("inf")):
                for foreach in (None, False, True):
                    parameters = []
                    for gradient in gradients:
                        parameter = nn.Parameter(distribute_tensor(torch.zeros_like(gradient), mesh, [placement]))
                        parameter.grad = distribute_tensor(gradient.clone(), mesh, [placement])
                        parameters.append(parameter)
                    reference = torch.linalg.vector_norm(torch.cat([g.flatten() for g in gradients]), norm_type)
                    norm = clip_grad_norm_(parameters, 5.0, norm_type, foreach=foreach)
                    assert not isinstance(norm, DTensor)
                    torch.testing.assert_close(norm, reference, rtol=1e-15, atol=0)
                    scale = torch.clamp(5.0 / (reference + 1.0e-6), max=1.0)
                    for parameter, gradient in zip(parameters, gradients, strict=True):
                        torch.testing.assert_close(parameter.grad.full_tensor(), gradient * scale, rtol=1e-15, atol=0)
        # A non-finite value in only one shard must be visible to both ranks.
        gradient = gradients[0].clone()
        gradient[0, 0] = float("nan")
        parameter = nn.Parameter(distribute_tensor(torch.zeros_like(gradient), mesh, [Shard(0)]))
        parameter.grad = distribute_tensor(gradient, mesh, [Shard(0)])
        before = parameter.grad.to_local().clone()
        with pytest.raises(RuntimeError, match="non-finite"):
            clip_grad_norm_([parameter], 5.0, error_if_nonfinite=True)
        torch.testing.assert_close(parameter.grad.to_local(), before, rtol=0, atol=0, equal_nan=True)
        dist.monitored_barrier(timeout=timedelta(seconds=10))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_cpu_dtensor_norm_and_clipping_agree_on_all_ranks(tmp_path):
    mp.spawn(_distributed_clipping, args=(str(tmp_path),), nprocs=2, join=True)
