"""Compare production pooled GAN backward with an independent full-sequence reference.

A tiny frozen feature map substitutes for Wan. Pooling, token normalization,
trackers, distributed attention, D/G losses and tracker gradient averaging use
production code. Three critics and a padded token grid exercise their composition.
"""
import copy
import json
import math
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from method.models.nextgan import (
    GANVideoModel,
    _GeneratorState,
    _DiscriminatorBatchState,
    _token_shard,
)
from method.objectives.gan import VideoRepresentationDiscriminator
from method.objectives.tracker import _freeze_spectral_norm_updates
from method.runtime.context_parallel import cat_outputs_cp_with_grad
from method.runtime.latent_features import pool_latent_features


class Representor(nn.Module):
    input_domain = 'latent'
    feat_dim = 4


def model(loss_mode, backend):
    m = GANVideoModel.__new__(GANVideoModel)
    nn.Module.__init__(m)
    m.config = SimpleNamespace(
        loss_mode=loss_mode,
        latent_feature_spatial_pool=(2, 2),
        tracker_context_parallel=False,
        tracker_context_parallel_size=4,
        decoder_pipeline_stages=1,
    )
    fields = []
    for _ in range(3):
        d = VideoRepresentationDiscriminator(
            Representor(),
            tracker=dict(
                hidden_dim=8, time_dim=8, depth=1, num_heads=4,
                compute_dtype='fp32', context_parallel_backend=backend,
                ring_math_attention=True, ring_math_dtype='float32',
                energy_reduction='sum' if loss_mode == 'nextgan' else 'mean',
            ),
            force_math_attention=loss_mode == 'nextgan',
        )
        d.init_tracker(6)
        with torch.no_grad():
            d.tracker.out_proj.weight.normal_(std=0.04)
        for _ in range(20):
            d.tracker.refresh_spectral_norm()
        fields.append(d)
    m.discriminators = nn.ModuleList(fields)
    m._pending_tracker_reductions = []
    m._tracker_grad_buffer_pool = {}
    m.net = SimpleNamespace(_cp_group=None)
    m.get_context_parallel_group = lambda: None
    return m


def prepare(m, raw, real, weight, teachers, text, time, mask, grid, group):
    rank = 0 if group is None else dist.get_rank(group)
    world = 1 if group is None else dist.get_world_size(group)
    student = F.linear(raw if group is None else raw.chunk(world, dim=1)[rank], weight)
    fake = [torch.tanh(F.linear(student, t)) for t in teachers]
    fullreal = [torch.tanh(F.linear(real, t)) for t in teachers]
    if group is not None:
        fake = [cat_outputs_cp_with_grad(v, 1, group) for v in fake]
    fake, grids = m._pool_latent_tracker_features(tuple(fake), (grid,) * 3)
    fullreal, _ = pool_latent_features(tuple(fullreal), (grid,) * 3, (2, 2))
    normalized_fake = []
    normalized_real = []
    for field, f, r in zip(m.discriminators, fake, fullreal):
        if group is not None:
            f, r = (_token_shard(f, world, rank), _token_shard(r, world, rank))
        normalized_fake.append(field.normalize(f))
        normalized_real.append(field.normalize(r).detach())
    state = _GeneratorState(tuple(normalized_fake), time, text, mask, grids)
    return _DiscriminatorBatchState(
        tuple(normalized_real), tuple(v.detach() for v in normalized_fake),
        time, state,
    )


def reference_d(m, b, alpha):
    losses = []
    for f, r, p, g in zip(
        m.discriminators, b.normalized_real_tokens,
        b.detached_fake_tokens, b.generator_state.token_grids,
    ):
        if m.config.loss_mode == 'nextgan':
            f.tracker.refresh_spectral_norm()
            x = (alpha * r + (1 - alpha) * p).detach().requires_grad_()
            with _freeze_spectral_norm_updates(f.tracker):
                energy = f.energy(
                    x, b.generator_state.text_embeddings, b.tracker_time,
                    b.generator_state.text_mask, token_grid_shape=g,
                )
                v = torch.autograd.grad(energy.sum(), x, create_graph=True)[0]
                losses.append((v - (r - p)).square().mean())
        else:
            text = b.generator_state.text_embeddings
            mask = b.generator_state.text_mask
            t = b.tracker_time
            energy = f.energy(
                torch.cat([r, p]), torch.cat([text, text]),
                torch.cat([t, t]), torch.cat([mask, mask]), token_grid_shape=g,
            )
            er, ef = energy.chunk(2)
            losses.append(F.softplus(-er).mean() + F.softplus(ef).mean())
    return torch.stack(losses).mean()


def reference_g(m, b):
    losses = []
    s = b.generator_state
    for f, p, g in zip(m.discriminators, s.graph_fake_tokens, s.token_grids):
        for parameter in f.tracker.parameters():
            parameter.requires_grad_(False)
        with _freeze_spectral_norm_updates(f.tracker):
            e = f.energy(
                p, s.text_embeddings, s.tracker_time, s.text_mask,
                token_grid_shape=g,
            )
            losses.append(
                F.softplus(-e).mean() if m.config.loss_mode == 'logistic'
                else -e.mean() / math.prod(g)
            )
    return torch.stack(losses).mean()


def relative(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def worker(rank, rendezvous, out):
    torch.set_num_threads(1)
    dist.init_process_group(
        'gloo', init_method=rendezvous, rank=rank, world_size=4,
        timeout=timedelta(seconds=100),
    )
    results = []
    try:
        for backend in ['ring', 'ulysses']:
            for objective in ['nextgan', 'logistic']:
                torch.manual_seed(191)
                ref = model(objective, backend)
                cp = copy.deepcopy(ref)
                cp.config.tracker_context_parallel = True
                cp.net = SimpleNamespace(_cp_group=dist.group.WORLD)
                cp.get_context_parallel_group = lambda: dist.group.WORLD
                for field in cp.discriminators:
                    field.tracker.set_context_parallel_group(dist.group.WORLD)
                    field.tracker._replicated_grad_parameters = tuple(
                        field.tracker.parameters()
                    )
                grid = (1, 6, 10)
                raw = torch.randn(2, math.prod(grid), 4)
                real = torch.randn_like(raw)
                teachers = [torch.randn(4, 4) for _ in range(3)]
                wr = nn.Parameter(torch.randn(4, 4) * 0.3)
                wp = nn.Parameter(wr.detach().clone())
                text = torch.randn(2, 3, 6)
                time = torch.full((2,), 1000.0)
                mask = torch.tensor([[True, True, True], [True, True, False]])
                br = prepare(ref, raw, real, wr, teachers, text, time, mask, grid, None)
                bp = prepare(
                    cp, raw, real, wp, teachers, text, time, mask, grid,
                    dist.group.WORLD,
                )
                torch.manual_seed(53)
                alpha = torch.rand(2, 1, 1)
                dr = reference_d(ref, br, alpha)
                dr.backward()
                torch.manual_seed(53)
                _, dc, _ = cp._compute_discriminator_step({}, 0, prepared_batch=bp)
                dc.backward()
                cp.on_after_backward(optimizer_key='discriminator')
                cp.wait_for_pending_tracker_reductions()
                average = dc.detach().clone()
                dist.all_reduce(average)
                average /= 4
                torch.testing.assert_close(average, dr.detach(), atol=2e-05, rtol=0.0002)
                errors = []
                for (name, a), (_, b) in zip(
                    cp.discriminators.named_parameters(),
                    ref.discriminators.named_parameters(), strict=True,
                ):
                    if a.grad is None and b.grad is None:
                        continue
                    ga = torch.zeros_like(a) if a.grad is None else a.grad
                    gb = torch.zeros_like(b) if b.grad is None else b.grad
                    errors.append(relative(ga, gb))
                    torch.testing.assert_close(
                        ga, gb, atol=2e-5, rtol=2e-3,
                        msg=f'{backend}/{objective} D {name}',
                    )
                # The generator must see the newly updated critic weights.
                for m in [ref, cp]:
                    optim = torch.optim.SGD(m.discriminators.parameters(), lr=0.0001)
                    optim.step()
                    optim.zero_grad(set_to_none=True)
                br = prepare(ref, raw, real, wr, teachers, text, time, mask, grid, None)
                bp = prepare(
                    cp, raw, real, wp, teachers, text, time, mask, grid,
                    dist.group.WORLD,
                )
                gr = reference_g(ref, br)
                gr.backward()
                _, gc = cp._compute_generator_step(bp.generator_state)
                gc.backward()
                dist.all_reduce(wp.grad)
                wp.grad /= 4
                ge = relative(wp.grad, wr.grad)
                torch.testing.assert_close(
                    wp.grad, wr.grad, atol=2e-5, rtol=2e-3,
                    msg=f'{backend}/{objective} G student',
                )
                assert all((p.grad is None for p in cp.discriminators.parameters()))
                results.append(dict(
                    backend=backend, objective=objective, d_loss=float(dr),
                    max_d_parameter_relative_error=max(errors),
                    g_student_relative_error=ge,
                ))
                if rank == 0:
                    print('COMPOSED_PARITY ' + json.dumps(results[-1]), flush=True)
        if rank == 0:
            Path(out).write_text(json.dumps(dict(
                passed=True, world=4, fields=3, grid=[1, 6, 10],
                pooled_tokens=15, rows=results,
            ), indent=2))
    finally:
        dist.destroy_process_group()


def test_pooled_gan_gradients_match_full_sequence_after_critic_update(tmp_path):
    output = tmp_path / 'verified.json'
    mp.spawn(worker, args=((tmp_path / 'store').as_uri(), str(output)), nprocs=4, join=True)
    proof = json.loads(output.read_text())
    assert proof['passed'] and len(proof['rows']) == 4
