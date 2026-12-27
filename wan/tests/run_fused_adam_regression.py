"""Real CUDA/TE regression suite; run on CUDA GPUs, optionally with torchrun.

torchrun --standalone --nproc_per_node=2 tests/run_fused_adam_regression.py
"""
import copy
import os
import tempfile
import warnings
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, Replicate, distribute_tensor
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

from method.checkpointing.dcp import OptimizerWrapper
from method.runtime.fused_adam_dtensor import FusedAdam
from method.runtime.optimizer_step import prepare_optimizer_step


def local(value):
    return value.to_local() if isinstance(value, DTensor) else value


def equal(a, b):
    torch.testing.assert_close(local(a), local(b), rtol=0, atol=0)


def optimizer(model, **kwargs):
    return FusedAdam(model.parameters(), lr=0.001, betas=(0.9, 0.99), capturable=True, master_weights=True, **kwargs)


class Model(torch.nn.Module):
    def __init__(self, mesh=None, placement=None, size=8):
        super().__init__()
        for name in ("weight", "unused"):
            value = torch.ones(size, device="cuda", dtype=torch.bfloat16)
            if mesh is not None:
                value = distribute_tensor(value, mesh, [placement or Shard(0)])
            setattr(self, name, torch.nn.Parameter(value))


def update(model, opt, value=1):
    model.weight.grad = torch.full_like(model.weight, value)
    if isinstance(model.weight, DTensor) and isinstance(model.weight.placements[0], Shard):
        model.weight.grad.to_local().mul_(dist.get_rank() + 1)
    opt.step()
    opt.zero_grad(set_to_none=True)


def amp_tests():
    for clip in (False, True):
        snapshots = []
        for enabled in (False, True):
            p = torch.nn.Parameter(torch.ones(8, device="cuda"))
            opt = FusedAdam([p], capturable=True, master_weights=True)
            scaler = torch.amp.GradScaler("cuda", enabled=enabled, init_scale=16)
            scaler.scale(p.sum()).backward()
            prepare_optimizer_step(SimpleNamespace(grad_clip_enabled=clip, grad_clip_norm=1), opt, scaler)
            scaler.step(opt)
            scaler.update()
            snapshots.append((p.detach().clone(), copy.deepcopy(opt.state[p])))
        equal(snapshots[0][0], snapshots[1][0])
        for key in snapshots[0][1]:
            equal(snapshots[0][1][key], snapshots[1][1][key])
    for initial_success in (False, True):
        p = torch.nn.Parameter(torch.ones(8, device="cuda"))
        opt = FusedAdam([p], capturable=True, master_weights=True, weight_decay=1)
        opt.initialize_state()
        scaler = torch.amp.GradScaler("cuda", init_scale=16)
        config = SimpleNamespace(grad_clip_enabled=True, grad_clip_norm=1, grad_clip_sanitize_nonfinite=True)
        if initial_success:
            scaler.scale(p.sum()).backward()
            prepare_optimizer_step(config, opt, scaler)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
        before = (p.detach().clone(), copy.deepcopy(opt.state[p]))
        scaler.scale(p.sum() * float("inf")).backward()
        prepare_optimizer_step(config, opt, scaler)
        scaler.step(opt)
        scaler.update()
        equal(p, before[0])
        for key in before[1]:
            equal(opt.state[p][key], before[1][key])
        assert opt.param_groups[0]["step"].item() == int(initial_success)
        assert scaler.get_scale() == 8
        opt.zero_grad()
        scaler.scale(p.sum()).backward()
        prepare_optimizer_step(config, opt, scaler)
        scaler.step(opt)
        scaler.update()
        assert opt.param_groups[0]["step"].item() == int(initial_success) + 1
    print("PASS AMP: scaled/unscaled x clipped/unclipped; first/later sanitized overflow; recovery", flush=True)


def direct_tests():
    model = Model()
    opt = optimizer(model)
    cold = opt.state_dict()
    assert cold["param_groups"][0]["step"].item() == 0
    assert len(cold["state"]) == 2 and model.weight.grad is None
    update(model, opt)
    saved = copy.deepcopy(opt.state_dict())
    other = Model()
    other.load_state_dict(model.state_dict())
    resumed = optimizer(other)
    resumed.load_state_dict(saved)
    for p, q in zip(model.parameters(), other.parameters()):
        for key in opt.state[p]:
            equal(opt.state[p][key], resumed.state[q][key])
            assert resumed.state[q][key].dtype == torch.float32
    update(model, opt)
    update(other, resumed)
    equal(model.weight, other.weight)
    equal(opt.state[model.weight]["master_param"], resumed.state[other.weight]["master_param"])
    corrupt = copy.deepcopy(saved)
    corrupt["state"][0].pop("master_param")
    try:
        resumed.load_state_dict(corrupt)
        raise AssertionError("corrupt v2 accepted")
    except ValueError:
        pass
    legacy = copy.deepcopy(saved)
    legacy["param_groups"][0].pop("fused_adam_state_version")
    for state in legacy["state"].values():
        state.pop("master_param")
    legacy["state"].pop(1)
    with warnings.catch_warnings(record=True) as caught:
        resumed.load_state_dict(legacy)
        assert any("Legacy FusedAdam" in str(w.message) for w in caught)
    equal(resumed.state[other.weight]["master_param"], other.weight.float())

    frozen = torch.nn.Module()
    frozen.trainable = torch.nn.Parameter(torch.ones(8, device="cuda"))
    frozen.fixed = torch.nn.Parameter(torch.ones(8, device="cuda"), requires_grad=False)
    frozen_opt = optimizer(frozen)
    frozen_opt.load_state_dict(copy.deepcopy(frozen_opt.state_dict()))
    empty_opt = FusedAdam([{"params": []}, {"params": [frozen.trainable]}], capturable=True, master_weights=True)
    empty_opt.load_state_dict(copy.deepcopy(empty_opt.state_dict()))
    pre_states, post_states = [], []
    frozen_opt.register_load_state_dict_pre_hook(lambda _, payload: pre_states.append(len(payload["state"])))
    frozen_opt.register_load_state_dict_post_hook(lambda opt: post_states.append(len(opt.state)))
    frozen_opt.load_state_dict(copy.deepcopy(frozen_opt.state_dict()))
    assert pre_states == [2] and post_states == [2]
    print("PASS direct state: FP32 exactness, unused params, no dummy step, strict v2, legacy", flush=True)


def dtype_tests():
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for capturable, master in ((False, False), (True, False), (True, True)):
            p = torch.nn.Parameter(torch.ones(8, device="cuda", dtype=dtype))
            opt = FusedAdam([p], capturable=capturable, master_weights=master)
            p.grad = torch.ones_like(p)
            opt.step()
            saved = copy.deepcopy(opt.state_dict())
            q = torch.nn.Parameter(p.detach().clone())
            resumed = FusedAdam([q], capturable=capturable, master_weights=master)
            resumed.load_state_dict(saved)
            for key in opt.state[p]:
                equal(opt.state[p][key], resumed.state[q][key])
            q.grad = torch.ones_like(q)
            opt.step()
            resumed.step()
            equal(p, q)
    print("PASS dtype matrix: FP16/BF16/FP32 x capturable/master modes", flush=True)


def trainer_skip_test():
    from test_gan_schedule import _trainer
    from test_trainer_amp import _Model, _Scheduler

    p = torch.nn.Parameter(torch.ones(8, device="cuda"))
    opt = FusedAdam([p], capturable=True, master_weights=True, weight_decay=1)
    scheduler = _Scheduler()
    model = _Model([opt], [scheduler])
    trainer = _trainer(1)
    trainer.config.trainer.grad_clip_enabled = True
    trainer.config.trainer.grad_clip_sanitize_nonfinite = True
    scaler = torch.amp.GradScaler("cuda", init_scale=16)
    for iteration, multiplier in enumerate((float("inf"), 1), 1):
        scaler.scale(p.sum() * multiplier).backward()
        trainer._step_optimizers(model, model, scaler, iteration=iteration)
        assert scheduler.steps == iteration - 1
        assert opt.param_groups[0]["step"].item() == iteration - 1
    print("PASS trainer scheduler skips sanitized overflow and resumes", flush=True)


def disk_tests(root, mesh):
    model = Model(mesh)
    opt = optimizer(model)
    update(model, opt)
    wrapper = OptimizerWrapper(model, opt)
    state = copy.deepcopy(wrapper.state_dict())
    dcp.save(state, checkpoint_id=root + "/new")
    metadata = dcp.FileSystemReader(root + "/new").read_metadata()
    for field in ("exp_avg", "exp_avg_sq", "master_param"):
        assert tuple(metadata.state_dict_metadata[f"state.weight.{field}"].size) == (8,)
    other = Model(mesh)
    other.load_state_dict(model.state_dict())
    resumed = optimizer(other)
    OptimizerWrapper(other, resumed).load_from_reader(dcp.FileSystemReader(root + "/new"))
    for p, q in zip(model.parameters(), other.parameters()):
        for key in opt.state[p]:
            equal(opt.state[p][key], resumed.state[q][key])
    update(model, opt)
    update(other, resumed)
    equal(model.weight, other.weight)
    for key in opt.state[model.weight]:
        equal(opt.state[model.weight][key], resumed.state[other.weight][key])

    # Same global checkpoint, different placements: load sharded into replicated.
    replica = Model(mesh, Replicate())
    replica_opt = optimizer(replica)
    OptimizerWrapper(replica, replica_opt).load_from_reader(dcp.FileSystemReader(root + "/new"))
    for key in opt.state[model.weight]:
        expected = state[f"state.weight.{key}"].full_tensor()
        equal(replica_opt.state[replica.weight][key], expected)

    bad_shape = Model(mesh, size=12)
    try:
        OptimizerWrapper(bad_shape, optimizer(bad_shape)).load_from_reader(dcp.FileSystemReader(root + "/new"))
        raise AssertionError("v2 shape mismatch accepted")
    except ValueError:
        pass
    corrupt = {key: value for key, value in state.items() if key != "state.weight.master_param"}
    dcp.save(corrupt, checkpoint_id=root + "/corrupt")
    try:
        OptimizerWrapper(other, resumed).load_from_reader(dcp.FileSystemReader(root + "/corrupt"))
        raise AssertionError("v2 missing master accepted")
    except (dcp.CheckpointException, ValueError):
        pass
    for checkpoint, target in (("corrupt", other), ("new", bad_shape)):
        try:
            OptimizerWrapper(target, optimizer(target)).load_from_reader(
                dcp.FileSystemReader(root + "/" + checkpoint),
                DefaultLoadPlanner(allow_partial_load=True),
            )
            raise AssertionError("permissive planner accepted broken v2 state")
        except ValueError:
            pass
    missing_step = {key: value for key, value in state.items() if key != "param_groups.weight.step"}
    dcp.save(missing_step, checkpoint_id=root + "/missing_step")
    try:
        OptimizerWrapper(other, resumed).load_from_reader(
            dcp.FileSystemReader(root + "/missing_step"), DefaultLoadPlanner(allow_partial_load=True)
        )
        raise AssertionError("missing group step accepted")
    except ValueError:
        pass

    # Legacy schema with global-shaped state is migratable, but not lossless.
    legacy = {key: value for key, value in state.items()
              if not key.endswith((".master_param", ".fused_adam_state_version")) and not key.startswith("state.unused.")}
    dcp.save(legacy, checkpoint_id=root + "/legacy")
    other.weight.data.fill_(2)
    with warnings.catch_warnings(record=True) as caught:
        OptimizerWrapper(other, resumed).load_from_reader(dcp.FileSystemReader(root + "/legacy"))
        assert any("not an exact resume" in str(w.message) for w in caught)
    equal(resumed.state[other.weight]["master_param"], other.weight.float())
    assert local(resumed.state[other.unused]["exp_avg"]).count_nonzero() == 0
    if dist.get_world_size() > 1:
        old_local = {key: local(value) if isinstance(value, DTensor) else value for key, value in legacy.items()}
        dcp.save(old_local, checkpoint_id=root + "/old_local")
        try:
            OptimizerWrapper(other, resumed).load_from_reader(dcp.FileSystemReader(root + "/old_local"))
            raise AssertionError("legacy local shards accepted")
        except ValueError as error:
            assert "rank-local" in str(error)
    print("PASS DCP: exact continuation, unused state, global shard metadata, resharding, legacy migration/rejection, v2 corruption/shape rejection", flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    amp_tests()
    direct_tests()
    dtype_tests()
    trainer_skip_test()
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    paths = [tempfile.mkdtemp(prefix="fused-adam-test-", dir="runs") if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(paths)
    disk_tests(paths[0], mesh)
    dist.barrier()
    print("ALL FUSED ADAM REGRESSIONS PASSED", flush=True)
    dist.destroy_process_group()
