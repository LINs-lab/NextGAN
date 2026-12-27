"""Native rCM role validation and model-only DCP restoration."""

import copy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.api import CheckpointException
from torch import nn

from method.checkpointing.dcp import DistributedCheckpointer, ModelWrapper
from method.checkpointing.distributed import VideoCheckpointer
from method.models.rcm import T2VDistillModel_rCM
from method.models.rcm_causal import T2VCausalModel
from method.models.tbsm import TBSMVideoModel
from third_party.imaginaire.config import CheckpointConfig


MODELS = (T2VDistillModel_rCM, T2VCausalModel)
CHECKPOINTERS = (DistributedCheckpointer, VideoCheckpointer)


def make_model(model_type, *, ema, fake_score):
    # Replace weights only. Use each production model's custom state methods
    # and its real ModelWrapper/DCP integration, including registered teachers.
    model = model_type.__new__(model_type)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(ema=SimpleNamespace(enabled=ema))
    model.net = nn.Linear(4, 4)
    model.net_fake_score = nn.Linear(4, 4) if fake_score else None
    model.net_teacher = nn.Linear(4, 4).requires_grad_(False)
    model.net_causal_teacher = nn.Linear(4, 4).requires_grad_(False)
    model.net_bidirectional_teacher = nn.Linear(4, 4).requires_grad_(False)
    if ema:
        model.net_ema = nn.Linear(4, 4).requires_grad_(False)
    return model


def assert_state_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("fake_score", [False, True])
def test_native_wrapper_preserves_enabled_roles_and_excludes_teachers(
    model_type, ema, fake_score
):
    source = make_model(model_type, ema=ema, fake_score=fake_score)
    expected = copy.deepcopy(ModelWrapper(source, strict=True).state_dict())
    prefixes = {key.split(".")[0] for key in expected}
    assert prefixes == (
        {"net"}
        | ({"net_ema"} if ema else set())
        | ({"net_fake_score"} if fake_score else set())
    )
    assert set(source.model_dict()) == (
        {"net", "fake_score"} if fake_score else {"net"}
    )
    restored = make_model(model_type, ema=ema, fake_score=fake_score)
    teacher_before = copy.deepcopy(restored.net_teacher.state_dict())
    ModelWrapper(restored, strict=True).load_state_dict(expected)
    assert_state_equal(ModelWrapper(restored).state_dict(), expected)
    assert_state_equal(restored.net_teacher.state_dict(), teacher_before)


@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("fake_score", [False, True])
def test_strict_native_load_rejects_unknown_or_disabled_roles_before_writing(
    model_type, ema, fake_score
):
    source = make_model(model_type, ema=ema, fake_score=fake_score)
    extras = ["unknown.weight"]
    if not ema:
        extras.append("net_ema.weight")
    if not fake_score:
        extras.append("net_fake_score.weight")
    for extra in extras:
        restored = make_model(model_type, ema=ema, fake_score=fake_score)
        before = copy.deepcopy(ModelWrapper(restored).state_dict())
        incoming = copy.deepcopy(ModelWrapper(source).state_dict())
        incoming[extra] = torch.ones(4, 4)
        with pytest.raises(RuntimeError, match="Unexpected key"):
            ModelWrapper(restored, strict=True).load_state_dict(incoming)
        assert_state_equal(ModelWrapper(restored).state_dict(), before)


@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("fake_score", [False, True])
def test_non_strict_native_load_keeps_compatibility_for_extra_roles(
    model_type, ema, fake_score
):
    source = make_model(model_type, ema=ema, fake_score=fake_score)
    expected = copy.deepcopy(ModelWrapper(source).state_dict())
    incoming = copy.deepcopy(expected)
    incoming["unknown.weight"] = torch.ones(4, 4)
    if not ema:
        incoming["net_ema.weight"] = torch.ones(4, 4)
    if not fake_score:
        incoming["net_fake_score.weight"] = torch.ones(4, 4)
    restored = make_model(model_type, ema=ema, fake_score=fake_score)
    ModelWrapper(restored, strict=False).load_state_dict(incoming)
    assert_state_equal(ModelWrapper(restored).state_dict(), expected)


@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("role", ["net", "net_ema", "net_fake_score"])
@pytest.mark.parametrize("invalid", ["missing", "shape"])
def test_strict_native_load_still_checks_enabled_role_keys_and_shapes(
    model_type, role, invalid
):
    source = make_model(model_type, ema=True, fake_score=True)
    incoming = copy.deepcopy(ModelWrapper(source).state_dict())
    key = role + ".weight"
    if invalid == "missing":
        del incoming[key]
    else:
        incoming[key] = torch.ones(1)
    with pytest.raises(RuntimeError, match="Missing key|size mismatch"):
        ModelWrapper(
            make_model(model_type, ema=True, fake_score=True), strict=True
        ).load_state_dict(incoming)


@pytest.fixture(scope="module")
def native_single_rank_dcp(tmp_path_factory):
    assert not dist.is_initialized()
    rendezvous = tmp_path_factory.mktemp("native-dcp") / "rendezvous"
    dist.init_process_group(
        "gloo", rank=0, world_size=1,
        init_method=rendezvous.as_uri(),
        timeout=timedelta(seconds=30),
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("loader_type", CHECKPOINTERS)
def test_native_model_only_dcp_roundtrip(
    native_single_rank_dcp, tmp_path, model_type, loader_type
):
    source = make_model(model_type, ema=True, fake_score=True)
    expected = copy.deepcopy(ModelWrapper(source, strict=True).state_dict())
    save_config = CheckpointConfig(strict_resume=True)
    checkpointer = VideoCheckpointer(
        save_config, SimpleNamespace(path_local=str(tmp_path / "save-job"))
    )
    checkpointer.save(
        source, {}, {}, torch.amp.GradScaler("cpu", enabled=False), iteration=7
    )
    checkpoint = Path(checkpointer.save_dirname) / "iter_000000007"
    restored = make_model(model_type, ema=True, fake_score=True)
    teacher_before = copy.deepcopy(restored.net_teacher.state_dict())
    load_config = CheckpointConfig(
        load_path=str(checkpoint), prefer_load_path=True,
        strict_resume=True, load_training_state=False,
    )
    loader = loader_type(
        load_config, SimpleNamespace(path_local=str(tmp_path / "load-job"))
    )
    assert loader.keys_to_resume_during_load() == ({"model"}, str(checkpoint))
    assert loader.load(restored) == 0
    assert_state_equal(ModelWrapper(restored).state_dict(), expected)
    assert_state_equal(restored.net_teacher.state_dict(), teacher_before)


@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("loader_type", CHECKPOINTERS)
@pytest.mark.parametrize("extra_role", ["unknown", "net_ema", "net_fake_score"])
@pytest.mark.parametrize("strict", [False, True])
def test_native_dcp_checks_source_roles_before_filtering_or_writing(
    native_single_rank_dcp, tmp_path, model_type, loader_type, extra_role, strict
):
    source = make_model(
        model_type, ema=extra_role == "net_ema",
        fake_score=extra_role == "net_fake_score",
    )
    with torch.no_grad():
        source.net.weight.fill_(4)
        source.net.bias.fill_(3)
    incoming = ModelWrapper(source).state_dict()
    if extra_role == "unknown":
        incoming["unknown.weight"] = torch.ones(4, 4)
    checkpoint = tmp_path / "source-checkpoint"
    dcp.save(incoming, checkpoint_id=checkpoint / "model")
    restored = make_model(model_type, ema=False, fake_score=False)
    before = copy.deepcopy(ModelWrapper(restored).state_dict())
    cfg = CheckpointConfig(
        load_path=str(checkpoint), prefer_load_path=True,
        strict_resume=strict, load_training_state=False,
    )
    loader = loader_type(
        cfg, SimpleNamespace(path_local=str(tmp_path / "load-job"))
    )
    if strict:
        with pytest.raises(CheckpointException, match="Unexpected key"):
            loader.load(restored)
        assert_state_equal(ModelWrapper(restored).state_dict(), before)
    else:
        loader.load(restored)
        assert_state_equal(restored.net.state_dict(), source.net.state_dict())


@pytest.mark.parametrize("loader_type", CHECKPOINTERS)
def test_strict_tbsm_model_only_dcp_preserves_intentional_matcher_subset(
    native_single_rank_dcp, tmp_path, loader_type
):
    def tbsm(*, matchers):
        model = TBSMVideoModel.__new__(TBSMVideoModel)
        nn.Module.__init__(model)
        model.net = nn.Linear(4, 4)
        model.matchers = nn.ModuleList([nn.Linear(4, 4)] if matchers else [])
        model.optimizer_dict = {}
        return model

    source = tbsm(matchers=True)
    checkpoint = tmp_path / "source-checkpoint"
    dcp.save(ModelWrapper(source).state_dict(), checkpoint_id=checkpoint / "model")
    restored = tbsm(matchers=False)
    cfg = CheckpointConfig(
        load_path=str(checkpoint), prefer_load_path=True,
        strict_resume=True, load_training_state=False,
    )
    loader_type(
        cfg, SimpleNamespace(path_local=str(tmp_path / "load-job"))
    ).load(restored)
    assert_state_equal(restored.net.state_dict(), source.net.state_dict())


@pytest.mark.parametrize("model_type", MODELS)
def test_explicit_ema_to_regular_selection_preserves_native_dcp_subset(
    native_single_rank_dcp, tmp_path, model_type
):
    source = make_model(model_type, ema=True, fake_score=True)
    checkpoint = tmp_path / "source-model"
    dcp.save(ModelWrapper(source).state_dict(), checkpoint_id=checkpoint)
    restored = make_model(model_type, ema=False, fake_score=False)
    wrapper = ModelWrapper(restored, strict=True, load_ema_to_reg=True)
    reader = dcp.FileSystemReader(checkpoint)
    checkpointer = DistributedCheckpointer(
        CheckpointConfig(strict_resume=True),
        SimpleNamespace(path_local=str(tmp_path / "load-job")),
    )
    planner = checkpointer._make_load_planner(model_wrapper=wrapper)
    state = wrapper.state_dict()
    assert all(key.startswith("net_ema.") for key in state)
    dcp.load(state, storage_reader=reader, planner=planner)
    wrapper.load_state_dict(state)
    assert_state_equal(restored.net.state_dict(), source.net_ema.state_dict())
