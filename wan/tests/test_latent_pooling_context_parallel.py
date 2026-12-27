"""Real CP collectives must preserve pooling VJPs across new shard boundaries."""
from datetime import timedelta
import math
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from method.models.nextgan import GANVideoModel, _token_shard
from method.runtime.context_parallel import cat_outputs_cp_with_grad
from method.runtime.latent_features import pool_latent_features


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=90))
    try:
        model = GANVideoModel.__new__(GANVideoModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(latent_feature_spatial_pool=(2, 2), tracker_context_parallel=True)
        model.net = SimpleNamespace(_cp_group=dist.group.WORLD)
        model._tracker_context_parallel_group = lambda: dist.group.WORLD
        for grid in [(1, 4, 4), (21, 30, 52)]:
            torch.manual_seed(91)
            full = torch.randn(2, math.prod(grid), 3, requires_grad=True)
            expected, grids = pool_latent_features((full,), (grid,), (2, 2))
            expected_gradient = torch.autograd.grad(expected[0].square().sum(), full)[0]
            local = full.detach().chunk(4, dim=1)[rank].clone().requires_grad_()
            gathered = cat_outputs_cp_with_grad(local, 1, dist.group.WORLD)
            actual, actual_grids = model._pool_latent_tracker_features((gathered,), (grid,))
            assert actual_grids == grids
            torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
            owned = _token_shard(actual[0], 4, rank)
            got = torch.autograd.grad(owned.square().sum(), local)[0]
            want = expected_gradient.chunk(4, dim=1)[rank]
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            # Real/D features do not introduce new backward collectives.
            detached, _ = model._pool_latent_tracker_features((gathered.detach(),), (grid,))
            assert not detached[0].requires_grad
            # A replicated full-sequence tracker loss already includes every
            # pooled cell on each rank and must not sum duplicated VJPs.
            model.config.tracker_context_parallel = False
            replica = local.detach().clone().requires_grad_()
            whole = cat_outputs_cp_with_grad(replica, 1, dist.group.WORLD)
            replicated, _ = model._pool_latent_tracker_features((whole,), (grid,))
            replica_gradient = torch.autograd.grad(replicated[0].square().sum(), replica)[0]
            torch.testing.assert_close(replica_gradient, want, rtol=0, atol=0)
            model.config.tracker_context_parallel = True
    finally:
        dist.destroy_process_group()


def test_pooling_repartition_keeps_all_source_gradients(tmp_path):
    mp.spawn(_worker, args=((tmp_path / 'rendezvous').as_uri(),), nprocs=4, join=True)


def test_identity_pool_keeps_the_existing_local_graph():
    model = GANVideoModel.__new__(GANVideoModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(latent_feature_spatial_pool=(1, 1))
    model.net = SimpleNamespace(_cp_group=None)
    value = torch.randn(1, 2, 3, requires_grad=True)
    result, grid = model._pool_latent_tracker_features((value,), ((1, 2, 4),))
    assert result[0] is value
    result[0].sum().backward()
    torch.testing.assert_close(value.grad, torch.ones_like(value))
