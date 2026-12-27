"""Native metadata errors must use DCP's collective error handling."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import copy
import json

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.checkpoint.api import CheckpointException

from method.checkpointing.dcp import DistributedCheckpointer, ModelWrapper
from method.checkpointing.distributed import VideoCheckpointer
from method.models.rcm import T2VDistillModel_rCM
from third_party.imaginaire.config import CheckpointConfig


def _model(*, ema):
    model = T2VDistillModel_rCM.__new__(T2VDistillModel_rCM)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(ema=SimpleNamespace(enabled=ema))
    model.net = nn.Linear(4, 4)
    model.net_fake_score = None
    if ema:
        model.net_ema = nn.Linear(4, 4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    return model


class _FailingMetadataReader(dcp.FileSystemReader):
    def read_metadata(self):
        if dist.get_rank() == 1:
            raise OSError("simulated rank-local metadata I/O failure")
        return super().read_metadata()


def _distributed_restore(rank, output):
    torch.set_num_threads(1)
    output = Path(output)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2,
        init_method=(output / "rendezvous").as_uri(),
        timeout=timedelta(seconds=20),
    )
    records = []
    try:
        for loader_type in (DistributedCheckpointer, VideoCheckpointer):
            for scenario in ("success", "metadata_io", "role_validation"):
                model = _model(ema=not (scenario == "role_validation" and rank == 1))
                before = copy.deepcopy(ModelWrapper(model).state_dict())
                config = CheckpointConfig(
                    load_path=str(output / "checkpoint"), prefer_load_path=True,
                    load_training_state=False, strict_resume=True,
                )
                loader = loader_type(
                    config,
                    SimpleNamespace(path_local=str(output / f"job-rank{rank}")),
                )
                if scenario == "metadata_io":
                    loader.get_storage_reader = _FailingMetadataReader
                error = None
                try:
                    loader.load(model)
                except CheckpointException as exc:
                    error = str(exc)
                if scenario == "success":
                    assert error is None
                    for key, value in model.net.state_dict().items():
                        expected = 4.0 if key == "weight" else 3.0
                        torch.testing.assert_close(value, torch.full_like(value, expected))
                    for key, value in model.net_ema.state_dict().items():
                        expected = 8.0 if key == "weight" else 5.0
                        torch.testing.assert_close(value, torch.full_like(value, expected))
                else:
                    expected_error = (
                        "rank-local metadata I/O failure"
                        if scenario == "metadata_io" else "Unexpected key"
                    )
                    assert error is not None and expected_error in error
                    after = ModelWrapper(model).state_dict()
                    assert after.keys() == before.keys()
                    for key in before:
                        torch.testing.assert_close(after[key], before[key], rtol=0, atol=0)
                # Both ranks must reach this collective after every failure;
                # the previous pre-DCP hook left the other rank in a timeout.
                dist.monitored_barrier(timeout=timedelta(seconds=5))
                records.append({
                    "loader": loader_type.__name__, "scenario": scenario,
                    "shared_checkpoint_error": error is not None,
                    "group_healthy": True,
                })
    finally:
        (output / f"rank{rank}.json").write_text(json.dumps(records, indent=2))
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_native_metadata_validation_is_collective_and_preserves_the_group(tmp_path):
    source = _model(ema=True)
    with torch.no_grad():
        source.net.weight.fill_(4)
        source.net.bias.fill_(3)
        source.net_ema.weight.fill_(8)
        source.net_ema.bias.fill_(5)
    dcp.save(ModelWrapper(source).state_dict(), checkpoint_id=tmp_path / "checkpoint/model")
    mp.spawn(_distributed_restore, args=(str(tmp_path),), nprocs=2, join=True)
    records = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in (0, 1)]
    assert records[0] == records[1]
    assert len(records[0]) == 6
