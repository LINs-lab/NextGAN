"""The shared non-DCP checkpointer also works without a process group."""

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from third_party.imaginaire.utils.checkpointer import Checkpointer


def test_plain_checkpoint_save_preserves_training_state(tmp_path):
    callbacks = Mock()
    config = SimpleNamespace(
        strict_resume=True, load_path=None, load_training_state=True,
        only_load_scheduler_state=False,
    )
    checkpointer = Checkpointer(config, SimpleNamespace(path_local=tmp_path), callbacks)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    checkpointer.save(model, optimizer, scheduler, scaler, iteration=7)
    saved = torch.load(tmp_path / "checkpoints/iter_000000007.pt", weights_only=False)
    assert saved["iteration"] == 7
    for name, value in model.state_dict().items():
        torch.testing.assert_close(saved["model"][name], value, rtol=0, atol=0)
    assert saved["optimizer"]["state"]
    assert saved["scheduler"] == scheduler.state_dict()
    assert saved["grad_scaler"] == scaler.state_dict()
    callbacks.on_save_checkpoint_end.assert_called_once_with(model=None, iteration=7)
