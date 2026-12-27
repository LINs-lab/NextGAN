"""The launcher recognizes checkpoint layouts written by production classes."""

from __future__ import annotations

import copy
from datetime import timedelta
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.checkpoint import FileSystemReader

import reproduce
from third_party.imaginaire.config import CheckpointConfig
from method.checkpointing.dcp import DistributedCheckpointer, ModelWrapper
from method.checkpointing.distributed import VideoCheckpointer
from method.models.nextgan import GANVideoModel
from method.models.nextgan2 import NextGAN2VideoModel
from method.models.rcm import T2VDistillModel_rCM
from method.models.rcm_causal import T2VCausalModel
from method.models.tbsm import TBSMVideoModel
from method.objectives.gan import VideoRepresentationDiscriminator
from method.objectives.nextgan2 import NextGAN2Scattering
from method.objectives.parameter_ema import TrainableParameterEMA
from method.objectives.tbsm import RepresentationScattering


@pytest.fixture
def checkpoint_group(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group(
        "gloo", rank=0, world_size=1,
        init_method=(tmp_path / "rendezvous").as_uri(), timeout=timedelta(seconds=30),
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


class _IdentityRepresentor(nn.Module):
    feat_dim = 4
    input_domain = "latent"
    layers = (11,)
    feature_input_signature = ("noisy", (0.0, 1000.0), 1.0)


def _model(method, fake):
    """Replace assets only; state_dict/model_dict retain production behavior."""
    cls = {
        "nextgan": GANVideoModel, "logistic": GANVideoModel,
        "nextgan2": NextGAN2VideoModel, "tbsm": TBSMVideoModel,
        "rcm": T2VDistillModel_rCM, "causal_rcm": T2VCausalModel,
    }[method]
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.net = nn.Linear(4, 4)
    model.config = SimpleNamespace(loss_mode=method, ema=SimpleNamespace(enabled=True))
    tracker = dict(hidden_dim=12, time_dim=8, depth=1, num_heads=2, compute_dtype="fp32")
    if method in {"rcm", "causal_rcm"}:
        model.net_fake_score = nn.Linear(4, 4) if fake else None
        model.net_ema = copy.deepcopy(model.net).requires_grad_(False)
        roles = {"net": model.net}
        if fake:
            roles["fake_score"] = model.net_fake_score
    else:
        if method in {"nextgan", "logistic"}:
            field = VideoRepresentationDiscriminator(
                _IdentityRepresentor(),
                tracker={**tracker, "energy_reduction": "sum" if method == "nextgan" else "mean"},
                force_math_attention=method == "nextgan",
            )
            field_name, role = "discriminators", "discriminator"
        elif method == "nextgan2":
            field = NextGAN2Scattering(_IdentityRepresentor(), tracker=tracker)
            field_name, role = "matchers", "tracker"
            model.generator_ema = TrainableParameterEMA(model.net)
            model.register_buffer("nextgan2_version", torch.tensor(2))
        else:
            field = RepresentationScattering(_IdentityRepresentor(), 0.9, 0.9, tracker)
            field_name, role = "matchers", "tracker"
        field.init_tracker(4)
        fields = nn.ModuleList([copy.deepcopy(field) for _ in range(3)])
        for branch, layer in zip(fields, (7, 11, 15), strict=True):
            branch.representor.layers = (layer,)
        setattr(model, field_name, fields)
        roles = {"net": model.net, role: fields}
    model.optimizer_dict = {
        role: torch.optim.AdamW(module.parameters(), lr=1e-3)
        for role, module in roles.items()
    }
    model.scheduler_dict = {
        role: torch.optim.lr_scheduler.StepLR(optimizer, step_size=2)
        for role, optimizer in model.optimizer_dict.items()
    }
    assert set(model.model_dict()) == set(roles)
    # Populate actual Adam state; this is a finite state fixture, not a
    # replacement for any method's scientific training objective.
    for role, module in model.model_dict().items():
        sum(parameter.square().sum() for parameter in module.parameters()
            if parameter.requires_grad).backward()
        model.optimizer_dict[role].step()
        model.scheduler_dict[role].step()
        model.optimizer_dict[role].zero_grad(set_to_none=True)
    return model


@pytest.mark.usefixtures("checkpoint_group")
@pytest.mark.parametrize("method,fake", [
    ("nextgan", False), ("logistic", False), ("nextgan2", False), ("tbsm", False),
    ("rcm", False), ("rcm", True), ("causal_rcm", False), ("causal_rcm", True),
])
def test_launcher_accepts_real_method_checkpoints_and_rejects_missing_roles(tmp_path, method, fake):
    model = _model(method, fake)
    roles = tuple(model.optimizer_dict)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    checkpointer = VideoCheckpointer(
        CheckpointConfig(strict_resume=True),
        SimpleNamespace(path_local=str(tmp_path / "job with spaces")),
    )
    checkpointer.save(model, model.optimizer_dict, model.scheduler_dict, scaler, iteration=7)
    checkpoint = Path(checkpointer.save_dirname) / "iter_000000007"
    expected = {"model", "trainer"} | {
        f"{kind}_{role}" for kind in ("optim", "scheduler") for role in roles
    }
    assert {path.name for path in checkpoint.iterdir()} == expected
    for component in expected:
        assert FileSystemReader(checkpoint / component).read_metadata().state_dict_metadata
    reproduce.check_checkpoint(checkpoint, full=True, roles=roles, multi=True)
    if method not in {"rcm", "causal_rcm"}:
        field_name = "discriminators" if method in {"nextgan", "logistic"} else "matchers"
        state = ModelWrapper(model, strict=True).state_dict()
        assert all(any(key.startswith(f"{field_name}.{i}.") for key in state) for i in range(3))
        restored = _model(method, fake)
        resume_config = CheckpointConfig(
            load_path=str(checkpoint), prefer_load_path=True,
            load_training_state=True, strict_resume=True,
        )
        restored_scaler = torch.amp.GradScaler("cpu", enabled=False)
        loader = VideoCheckpointer(resume_config, SimpleNamespace(path_local=str(tmp_path / "restored")))
        assert loader.load(restored, restored.optimizer_dict, restored.scheduler_dict, restored_scaler) == 7
        torch.testing.assert_close(ModelWrapper(restored, strict=True).state_dict(), state, rtol=0, atol=0)
        for role in roles:
            torch.testing.assert_close(
                restored.optimizer_dict[role].state_dict(), model.optimizer_dict[role].state_dict(),
                rtol=0, atol=0,
            )
            assert restored.scheduler_dict[role].state_dict() == model.scheduler_dict[role].state_dict()
        assert restored_scaler.state_dict() == scaler.state_dict()
    missing = "optim_" + roles[-1]
    shutil.rmtree(checkpoint / missing)
    # Sampling intentionally needs only model weights; full training restore
    # must still reject the absent optimizer role.
    reproduce.check_checkpoint(checkpoint, full=False)
    with pytest.raises(reproduce.ReproductionError, match=missing):
        reproduce.check_checkpoint(checkpoint, full=True, roles=roles, multi=True)


@pytest.mark.usefixtures("checkpoint_group")
def test_launcher_accepts_real_single_optimizer_checkpointer_layout(tmp_path):
    model = nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2)
    model(torch.ones(1, 4)).sum().backward()
    optimizer.step()
    scheduler.step()
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    checkpointer = DistributedCheckpointer(
        CheckpointConfig(strict_resume=True), SimpleNamespace(path_local=str(tmp_path / "plain job")),
    )
    checkpointer.save(model, optimizer, scheduler, scaler, iteration=7)
    checkpoint = Path(checkpointer.save_dirname) / "iter_000000007"
    assert {path.name for path in checkpoint.iterdir()} == {"model", "optim", "scheduler", "trainer"}
    reproduce.check_checkpoint(checkpoint, full=True, multi=False)
    shutil.rmtree(checkpoint / "scheduler")
    with pytest.raises(reproduce.ReproductionError, match="scheduler"):
        reproduce.check_checkpoint(checkpoint, full=True, multi=False)
