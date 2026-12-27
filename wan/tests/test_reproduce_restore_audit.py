"""Real DCP boundaries of the unified training and checkpoint sampling entry."""

from __future__ import annotations

import copy
from datetime import timedelta
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.api import CheckpointException

import reproduce
from method.checkpointing.dcp import ModelWrapper
from method.checkpointing.distributed import VideoCheckpointer
from test_reproduce_integration import _model
from third_party.imaginaire.config import CheckpointConfig
from third_party.imaginaire.lazy_config import instantiate


@pytest.fixture
def saved_nextgan2(tmp_path):
    """Use the actual model state contract, optimizer roles and DCP writer."""
    assert not dist.is_initialized()
    dist.init_process_group(
        "gloo", rank=0, world_size=1, timeout=timedelta(seconds=30),
        init_method=(tmp_path / "rendezvous").as_uri(),
    )
    try:
        source = _model("nextgan2", False)
        job = SimpleNamespace(path_local=str(tmp_path / "job with spaces"))
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        writer = VideoCheckpointer(CheckpointConfig(strict_resume=True), job)
        writer.save(source, source.optimizer_dict, source.scheduler_dict, scaler, iteration=7)
        path = Path(writer.save_dirname) / "iter_000000007"
        yield source, writer, path, job, scaler
    finally:
        dist.destroy_process_group()


def _args(*extra):
    return reproduce.parser().parse_args([
        "check", "-e", "nextgan2/wan21_1p3b", "--nproc-per-node", "8", *extra,
    ])


def _sample_config(checkpoint, monkeypatch, tmp_path):
    args = _args(
        "--action", "sample", "--checkpoint", str(checkpoint),
        "--sample-output", str(tmp_path / "videos"), "--sample-cp", "1", "--sample-fsdp", "1",
    )
    experiment, = reproduce.select_experiments(args)
    env = reproduce.experiment_environment(reproduce.runtime_environment(args), experiment)
    # load_config uses the same process environment as the launched worker.
    # Keep this test's changes local without replacing its production behavior.
    for name in ("RCM_DATA_ROOT", "IMAGINAIRE_OUTPUT_ROOT"):
        monkeypatch.setenv(name, env[name])
    return reproduce.load_config(args, experiment, "sample", env)


def _state_equal(left, right):
    if torch.is_tensor(left):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return set(left) == set(right) and all(_state_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            _state_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return type(left) is type(right) and left == right


def _storage_entries(model_path):
    return tuple(FileSystemReader(model_path).read_metadata().storage_data.values())


@pytest.mark.parametrize("damage", ["missing_reference", "truncated_reference", "bad_metadata"])
def test_dcp_presence_check_rejects_unreadable_or_incomplete_referenced_storage(saved_nextgan2, damage):
    _, _, checkpoint, _, _ = saved_nextgan2
    model_path = checkpoint / "model"
    entries = _storage_entries(model_path)
    referenced = model_path / entries[0].relative_path
    if damage == "missing_reference":
        referenced.unlink()
        # An unrelated payload must not hide the missing metadata reference.
        (model_path / "unrelated.distcp").write_bytes(b"not a referenced shard")
    elif damage == "truncated_reference":
        required_size = max(
            entry.offset + entry.length for entry in entries
            if entry.relative_path == entries[0].relative_path
        )
        with referenced.open("r+b") as handle:
            handle.truncate(required_size - 1)
    else:
        (model_path / ".metadata").write_bytes(b"not readable DCP metadata")
    with pytest.raises(reproduce.ReproductionError):
        reproduce.check_checkpoint(checkpoint)


def test_real_split_checkpoint_is_accepted_and_loaded(saved_nextgan2, monkeypatch, tmp_path):
    source, _, checkpoint, job, _ = saved_nextgan2
    model_path = checkpoint / "model"
    shutil.rmtree(model_path)
    expected = copy.deepcopy(ModelWrapper(source, strict=True).state_dict())
    dcp.save(expected, storage_writer=FileSystemWriter(model_path, single_file_per_rank=False))
    assert len({entry.relative_path for entry in _storage_entries(model_path)}) > 1
    reproduce.check_checkpoint(checkpoint, full=True, roles=("net", "tracker"))
    config = _sample_config(checkpoint, monkeypatch, tmp_path)
    target = _model("nextgan2", False)
    loader = instantiate(config.checkpoint.type, config.checkpoint, job, callbacks=None)
    assert loader.load(target) == 0
    assert _state_equal(expected, ModelWrapper(target, strict=True).state_dict())


def test_sampler_prepare_loads_model_and_ema_without_training_components(saved_nextgan2, monkeypatch, tmp_path):
    source, _, checkpoint, job, _ = saved_nextgan2
    expected = copy.deepcopy(ModelWrapper(source, strict=True).state_dict())
    assert any(key.startswith("generator_ema.") for key in expected)
    for component in checkpoint.iterdir():
        if component.name != "model":
            shutil.rmtree(component)
    # The sampler must select its explicit checkpoint even if the output job has
    # a latest pointer to an unrelated or unavailable training checkpoint.
    (Path(job.path_local) / "checkpoints" / "latest_checkpoint.txt").write_text("unavailable\n")
    config = _sample_config(checkpoint, monkeypatch, tmp_path)
    assert [tuple(field["representor"]["layers"]) for field in config.model.config.matchers] == [
        (7,), (11,), (15,),
    ]
    assert all(any(key.startswith(f"matchers.{index}.") for key in expected) for index in range(3))
    assert config.checkpoint.strict_resume and config.checkpoint.prefer_load_path
    assert not config.checkpoint.load_training_state
    loader = instantiate(config.checkpoint.type, config.checkpoint, job, callbacks=None)
    keys, selected = loader.keys_to_resume_during_load()
    assert keys == {"model"} and Path(selected).resolve() == checkpoint.resolve()
    reproduce.check_checkpoint(checkpoint)
    target = _model("nextgan2", False)
    assert loader.load(target) == 0
    assert _state_equal(expected, ModelWrapper(target, strict=True).state_dict())


def test_real_full_restore_and_explicit_resume_precede_auto_latest(saved_nextgan2, monkeypatch, tmp_path):
    source, writer, checkpoint, job, scaler = saved_nextgan2
    expected = copy.deepcopy(ModelWrapper(source, strict=True).state_dict())
    expected_optim = {key: copy.deepcopy(value.state_dict()) for key, value in source.optimizer_dict.items()}
    with torch.no_grad():
        source.net.weight.add_(1)
    writer.save(source, source.optimizer_dict, source.scheduler_dict, scaler, iteration=8)
    automatic = VideoCheckpointer(CheckpointConfig(strict_resume=True), job)
    auto_keys, auto_path = automatic.keys_to_resume_during_load()
    assert auto_keys == {"model", "optim", "scheduler", "trainer"}
    assert Path(auto_path).name == "iter_000000008"

    # --resume is resolved before subprocess cwd changes to the source root.
    monkeypatch.chdir(tmp_path)
    relative = checkpoint.relative_to(tmp_path)
    args = _args("--resume", str(relative))
    experiment, = reproduce.select_experiments(args)
    env = reproduce.experiment_environment(reproduce.runtime_environment(args), experiment)
    for name in ("RCM_DATA_ROOT", "IMAGINAIRE_OUTPUT_ROOT"):
        monkeypatch.setenv(name, env[name])
    config = reproduce.load_config(args, experiment, "train", env)
    loader = instantiate(config.checkpoint.type, config.checkpoint, job, callbacks=None)
    keys, selected = loader.keys_to_resume_during_load()
    assert keys == auto_keys and Path(selected).resolve() == checkpoint.resolve()
    target = _model("nextgan2", False)
    for optimizer in target.optimizer_dict.values():
        optimizer.state.clear()
    assert all(not optimizer.state for optimizer in target.optimizer_dict.values())
    assert loader.load(target, target.optimizer_dict, target.scheduler_dict, scaler) == 7
    assert _state_equal(expected, ModelWrapper(target, strict=True).state_dict())
    assert all(_state_equal(expected_optim[key], optimizer.state_dict())
               for key, optimizer in target.optimizer_dict.items())
    assert all(_state_equal(source.scheduler_dict[key].state_dict(), scheduler.state_dict())
               for key, scheduler in target.scheduler_dict.items())


def test_whole_checkpoint_override_cannot_bypass_resume_policy(saved_nextgan2):
    _, _, checkpoint, _, _ = saved_nextgan2
    override = "checkpoint={load_path:" + json.dumps(str(checkpoint)) + ",prefer_load_path:true,load_training_state:false}"
    args = _args("--set", override)
    experiment, = reproduce.select_experiments(args)
    with pytest.raises(reproduce.ReproductionError, match="resume"):
        reproduce.train_overrides(args, experiment)


def test_training_restore_rejects_model_only_selection(saved_nextgan2, monkeypatch, tmp_path):
    _, _, checkpoint, _, _ = saved_nextgan2
    args = _args()
    experiment, = reproduce.select_experiments(args)
    env = reproduce.experiment_environment(reproduce.runtime_environment(args), experiment)
    for name in ("RCM_DATA_ROOT", "IMAGINAIRE_OUTPUT_ROOT"):
        monkeypatch.setenv(name, env[name])
    config = reproduce.load_config(args, experiment, "train", env)
    config.checkpoint.load_path = str(checkpoint)
    config.checkpoint.prefer_load_path = True
    config.checkpoint.load_training_state = False
    with pytest.raises(reproduce.ReproductionError, match="full|Incomplete"):
        reproduce.check_training_restore(config, config.model.config, experiment)


def test_recipe_relative_full_restore_uses_worker_source_root(saved_nextgan2, monkeypatch, tmp_path):
    _, _, checkpoint, _, _ = saved_nextgan2
    args = _args()
    experiment, = reproduce.select_experiments(args)
    env = reproduce.experiment_environment(reproduce.runtime_environment(args), experiment)
    for name in ("RCM_DATA_ROOT", "IMAGINAIRE_OUTPUT_ROOT"):
        monkeypatch.setenv(name, env[name])
    config = reproduce.load_config(args, experiment, "train", env)
    config.checkpoint.load_path = checkpoint.name
    config.checkpoint.prefer_load_path = True
    config.checkpoint.load_training_state = True
    caller = tmp_path / "another caller directory"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setattr(reproduce, "ROOT", checkpoint.parent)
    selected = reproduce.check_training_restore(config, config.model.config, experiment)
    assert Path(selected).resolve() == checkpoint.resolve()


def test_sampler_remains_strict_when_generator_ema_is_absent(saved_nextgan2, monkeypatch, tmp_path):
    source, _, checkpoint, job, _ = saved_nextgan2
    model_path = checkpoint / "model"
    stripped = {key: value for key, value in ModelWrapper(source, strict=True).state_dict().items()
                if not key.startswith("generator_ema.")}
    shutil.rmtree(model_path)
    dcp.save(stripped, storage_writer=FileSystemWriter(model_path))
    # Payload completeness does not replace the actual loader's requested-key
    # checks, and does not reject inference's intentional source subsets.
    reproduce.check_checkpoint(checkpoint)
    config = _sample_config(checkpoint, monkeypatch, tmp_path)
    loader = instantiate(config.checkpoint.type, config.checkpoint, job, callbacks=None)
    with pytest.raises(CheckpointException, match="generator_ema"):
        loader.load(_model("nextgan2", False))


@pytest.mark.parametrize("retained_fields", [1, 2])
@pytest.mark.parametrize("training", [False, True])
def test_three_field_restore_rejects_old_or_incomplete_model(
    saved_nextgan2, monkeypatch, tmp_path, retained_fields, training,
):
    source, _, checkpoint, job, scaler = saved_nextgan2
    state = ModelWrapper(source, strict=True).state_dict()
    # Keep valid generator/EMA tensors and all other checkpoint components;
    # only remove the missing latent branches, as in a previous single-field run.
    missing = tuple(f"matchers.{index}." for index in range(retained_fields, 3))
    state = {key: value for key, value in state.items() if not key.startswith(missing)}
    shutil.rmtree(checkpoint / "model")
    dcp.save(state, checkpoint_id=checkpoint / "model")
    if training:
        args = _args("--resume", str(checkpoint))
        experiment, = reproduce.select_experiments(args)
        env = reproduce.experiment_environment(reproduce.runtime_environment(args), experiment)
        for name in ("RCM_DATA_ROOT", "IMAGINAIRE_OUTPUT_ROOT"):
            monkeypatch.setenv(name, env[name])
        config = reproduce.load_config(args, experiment, "train", env)
    else:
        config = _sample_config(checkpoint, monkeypatch, tmp_path)
    loader = instantiate(config.checkpoint.type, config.checkpoint, job, callbacks=None)
    target = _model("nextgan2", False)
    with pytest.raises(CheckpointException, match="Missing key"):
        loader.load(
            target, target.optimizer_dict if training else None,
            target.scheduler_dict if training else None, scaler if training else None,
        )
