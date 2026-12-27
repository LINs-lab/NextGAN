"""Exercise Wan synchronization with real CPU collectives, including CP subgroups."""

from datetime import timedelta
from time import monotonic
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from method.conditioning import DataType, TextCondition
from method.models.representation_base import WanRepresentationModel
from method.runtime import context_parallel as cp_ops


def _equal(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _source(group):
    return dist.get_rank() if group is None else min(dist.get_process_group_ranks(group))


class _WanHarness(WanRepresentationModel):
    def __init__(self, group, dtype=torch.float32, *, shares_condition=True):
        torch.nn.Module.__init__(self)
        self._group = group
        self.precision = dtype
        self.tensor_kwargs = {"device": "cpu", "dtype": dtype}
        self.shares_condition = shares_condition
        self.config = SimpleNamespace(
            guidance_scale=1.0 if shares_condition else 2.0,
            rcm_sigma_max=80.0,
            rcm_mid_timesteps=(1.3, 1.0, 0.6),
            rcm_train_time_mean=0.0,
            rcm_train_time_std=1.6,
        )
        self.weight = torch.nn.Parameter(torch.tensor(0.25))
        self.grad_modes = []

    def get_context_parallel_group(self):
        return self._group

    @staticmethod
    def _normalize_cached_latents(value):
        return value + 1

    def _get_condition_uncondition(self, batch):
        text = batch["t5_text_embeddings"]
        condition = TextCondition(crossattn_emb=text, data_type=DataType.IMAGE)
        uncondition = condition if self.shares_condition else TextCondition(
            crossattn_emb=3 - text[:, :2], data_type=DataType.IMAGE
        )
        return condition, uncondition

    def _predict_x0_cfg(self, value, timestep, condition, uncondition):
        self.grad_modes.append(torch.is_grad_enabled())
        context = condition.crossattn_emb.float().mean(dim=(1, 2))
        if not self.shares_condition:
            unconditional = uncondition.crossattn_emb.float().mean(dim=(1, 2))
            context = unconditional + self.config.guidance_scale * (context - unconditional)
        context = context.reshape((-1,) + (1,) * (value.ndim - 1))
        return value.float() * self.weight + context / 100 - self._sigma(timestep, value) * self.weight


class _SlowWanHarness(_WanHarness):
    """The previous shape-agnostic synchronization remains the parity oracle."""

    def sync(self, *args, tensor_contract=None):
        del tensor_contract
        group = self.get_context_parallel_group()
        if group is None or dist.get_world_size(group) == 1:
            result = args
        else:
            result = tuple(
                cp_ops.broadcast(value, group)
                if isinstance(value, torch.Tensor)
                else value.broadcast(group)
                for value in args
            )
        return result[0] if len(result) == 1 else result


def _payload(source, batch_size):
    return (
        torch.arange(batch_size * 2, dtype=torch.float32).reshape(batch_size, 2) + source,
        torch.arange(batch_size * 6, dtype=torch.bfloat16).reshape(batch_size, 2, 3) + source,
        torch.arange(batch_size * 2).reshape(batch_size, 2).remainder(2).bool(),
    )


def _check_packed_broadcast(group):
    source = _source(group)
    for batch_size in (2, 1):
        expected = _payload(source, batch_size)
        if batch_size == 2:
            expected = (expected[0], expected[1].transpose(1, 2), expected[2])
            assert not expected[1].is_contiguous()
        values = expected if dist.get_rank() == source else (
            torch.empty(1, dtype=torch.int64),
            torch.empty((), dtype=torch.float64),
            torch.empty(1, 1, 1, dtype=torch.uint8),
        )
        with (
            mock.patch.object(cp_ops, "broadcast_object_list", wraps=cp_ops.broadcast_object_list) as metadata,
            mock.patch.object(dist, "broadcast", wraps=dist.broadcast) as data,
        ):
            result = cp_ops.broadcast_tensors(values, group)
        assert metadata.call_count == 1
        assert data.call_count == len(values)
        for received, original, wanted in zip(result, values, expected):
            _equal(received, wanted)
            assert received.is_contiguous()
            assert (received is original) == (dist.get_rank() == source and original.is_contiguous())


def _check_warmed_fast_sync(group):
    model = _WanHarness(group)
    contract = "test.wan.multiple-tensors"
    model.sync(*_payload(dist.get_rank(), 2), tensor_contract=contract)
    for batch_size in (2, 1):
        values = _payload(dist.get_rank(), batch_size)
        with (
            mock.patch.object(cp_ops, "broadcast_object_list", side_effect=AssertionError("repeated metadata broadcast")),
            mock.patch.object(dist, "all_gather_object", side_effect=AssertionError("repeated metadata validation")),
            mock.patch.object(dist, "broadcast", wraps=dist.broadcast) as data,
        ):
            result = model.sync(*values, tensor_contract=contract)
        assert data.call_count == len(values)
        for received, expected in zip(result, _payload(_source(group), batch_size)):
            _equal(received, expected)


def _batch(source, batch_size, dtype, *, supplied_mask):
    text = torch.arange(batch_size * 12, dtype=torch.float32).reshape(batch_size, 4, 3) + source + 1
    text[:, 1] = 0
    text[:, 3] = 0
    result = {
        "latents": torch.arange(batch_size * 8, dtype=dtype).reshape(batch_size, 2, 1, 2, 2) + source,
        "t5_text_embeddings": text.to(dtype),
    }
    if supplied_mask:
        # Explicit masks may differ from the nonzero-embedding heuristic.
        result["text_attention_mask"] = torch.tensor([[1, 1, 0, 0]], dtype=torch.int64).expand(batch_size, -1).clone()
    return result


def _check_preparation(group, dtype, batch_size, shares_condition, supplied_mask):
    source = _source(group)
    expected = _batch(source, batch_size, dtype, supplied_mask=supplied_mask)
    local = {key: value.clone() for key, value in expected.items()}
    if dist.get_rank() != source:
        local = {
            "latents": torch.tensor([-10], dtype=torch.int64),
            "t5_text_embeddings": torch.ones(1, 2, 3, dtype=torch.float64),
        }
        if supplied_mask:
            local["text_attention_mask"] = torch.zeros(1, 2, dtype=torch.uint8)
    model = _WanHarness(group, dtype, shares_condition=shares_condition)
    with mock.patch.object(cp_ops, "broadcast_object_list", wraps=cp_ops.broadcast_object_list) as metadata:
        clean, condition, uncondition, text, mask = model._prepare_conditioned_batch(local)
    parallel = group is not None and dist.get_world_size(group) > 1
    assert metadata.call_count == int(parallel)
    _equal(clean, expected["latents"] + 1)
    _equal(text, expected["t5_text_embeddings"])
    expected_mask = expected.get("text_attention_mask", expected["t5_text_embeddings"].ne(0).any(dim=-1)).bool()
    _equal(mask, expected_mask)
    assert text is condition.crossattn_emb
    assert (condition is uncondition) == shares_condition
    assert condition.data_type == uncondition.data_type == DataType.VIDEO
    assert condition.is_broadcasted == uncondition.is_broadcasted == parallel
    _equal(uncondition.crossattn_emb, text if shares_condition else 3 - text[:, :2])
    return condition, uncondition


def _run_rollout(model, condition, uncondition, initial_noise, steps):
    # Different rank streams ensure that deleting the data broadcasts would fail.
    torch.manual_seed(1300 + dist.get_rank())
    generator = torch.Generator().manual_seed(2700 + dist.get_rank())
    with mock.patch.object(cp_ops, "broadcast_object_list", wraps=cp_ops.broadcast_object_list) as metadata:
        result = model.backward_simulation(
            condition,
            uncondition,
            initial_noise.shape,
            steps,
            with_grad=True,
            initial_noise=initial_noise.clone(),
            noise_generator=generator,
            randomize_timesteps=True,
            return_artifacts=True,
        )
    if not isinstance(model, _SlowWanHarness):
        # Initial noise accepts arbitrary metadata; timestep/re-noise do not
        # repeat its object-metadata exchange, even on their first invocation.
        assert metadata.call_count == 1
    result.output.square().sum().backward()
    assert model.grad_modes == [False] * (steps - 1) + [True]
    return result


def _check_rollout(group, dtype, batch_size, steps, *, placeholder=False, frames=1):
    shares_condition = steps == 1
    condition, uncondition = _check_preparation(group, dtype, batch_size, shares_condition, False)
    initial = torch.arange(batch_size * 8 * frames, dtype=dtype).reshape(batch_size, 2, frames, 2, 2) / 8 + dist.get_rank()
    if placeholder and dist.get_rank() != _source(group):
        initial = torch.tensor([-1], dtype=torch.int64)
    slow = _SlowWanHarness(group, dtype, shares_condition=shares_condition)
    fast = _WanHarness(group, dtype, shares_condition=shares_condition)
    expected = _run_rollout(slow, condition, uncondition, initial, steps)
    actual = _run_rollout(fast, condition, uncondition, initial, steps)
    for value, reference in zip(actual.trajectory, expected.trajectory):
        assert value.shape == (batch_size, 1)
        _equal(value, reference)
    assert len(actual.trajectory) == steps + 1
    _equal(actual.output, expected.output)
    _equal(actual.pre_final_latent, expected.pre_final_latent)
    _equal(actual.final_noise, expected.final_noise)
    _equal(fast.weight.grad, slow.weight.grad)
    assert fast.weight.grad.abs().item() > 0
    assert not actual.final_noise.requires_grad

    signature = torch.cat([
        actual.output.detach().flatten(), actual.final_noise.float().flatten(),
        *(value.flatten() for value in actual.trajectory), fast.weight.grad.reshape(1),
    ])
    gathered = [torch.empty_like(signature) for _ in range(dist.get_world_size(group))]
    dist.all_gather(gathered, signature, group=group)
    for value in gathered:
        _equal(value, signature)


def _check_disabled(group):
    values = _payload(dist.get_rank(), 1)
    with mock.patch.object(cp_ops, "broadcast_object_list", side_effect=AssertionError("unnecessary collective")):
        assert cp_ops.broadcast_tensors(values, group) is values
        _check_preparation(group, torch.float32, 1, True, True)
        _check_preparation(group, torch.bfloat16, 2, False, False)


def _distributed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=45)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=rendezvous, timeout=timeout)
    try:
        pairs = [dist.new_group(ranks, timeout=timeout) for ranks in ([0, 1], [2, 3])]
        singleton = dist.new_group([0], timeout=timeout)
        _check_disabled(None)
        if rank == 0:
            _check_disabled(singleton)
        dist.barrier()
        for group in (dist.group.WORLD, pairs[rank // 2]):
            _check_packed_broadcast(group)
            _check_warmed_fast_sync(group)
            for dtype in (torch.float32, torch.bfloat16):
                for batch_size in (2, 1):
                    for shares_condition in (True, False):
                        for supplied_mask in (True, False):
                            _check_preparation(group, dtype, batch_size, shares_condition, supplied_mask)
                for batch_size, steps in ((2, 1), (1, 2), (2, 4), (1, 4)):
                    _check_rollout(group, dtype, batch_size, steps)
            _check_rollout(group, torch.float32, 2, 2, placeholder=True)
            _check_rollout(group, torch.float32, 1, 4, frames=2)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_wan_sync_cp4_and_cp2_preserve_conditioning_rollouts_and_gradients(tmp_path):
    context = mp.spawn(
        _distributed_worker,
        args=(f"file://{tmp_path / 'wan-sync-rendezvous'}",),
        nprocs=4,
        join=False,
    )
    deadline = monotonic() + 150
    try:
        while not context.join(timeout=1):
            if monotonic() >= deadline:
                raise TimeoutError("four-rank Wan synchronization regression exceeded 150 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
