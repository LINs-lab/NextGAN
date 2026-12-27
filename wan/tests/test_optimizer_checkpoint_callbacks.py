"""Optimizer-only resume must still deliver the restored payload to callbacks."""
from unittest import mock

import pytest

from method.checkpointing.dcp import DistributedCheckpointer
from method.checkpointing.distributed import VideoCheckpointer


@pytest.mark.parametrize("distill", [False, True])
def test_optimizer_only_resume_callback(distill):
    cls = VideoCheckpointer if distill else DistributedCheckpointer
    module = "method.checkpointing.distributed" if distill else "method.checkpointing.dcp"
    checkpointer = cls.__new__(cls)
    checkpointer.callbacks = mock.Mock()
    checkpointer.keys_to_resume_during_load = mock.Mock(return_value=({"optim"}, "/checkpoint"))
    checkpointer._check_checkpoint_exists = mock.Mock()
    checkpointer._make_load_planner = mock.Mock()
    checkpointer.get_storage_reader = mock.Mock()
    model = mock.Mock()
    model.model_dict.return_value = {"net": model}
    payload = {"restored": 1}
    with (
        mock.patch(module + ".OptimizerWrapper") as wrapper,
        mock.patch("torch.distributed.barrier"),
        mock.patch("torch.cuda.empty_cache"),
    ):
        wrapper.return_value.load_from_reader.return_value = payload
        if distill:
            checkpointer.load(model, optimizer_dict={"net": mock.Mock()})
        else:
            checkpointer.load(model, optimizer=mock.Mock())
    checkpointer.callbacks.on_load_checkpoint.assert_called_once_with(model, state_dict=payload)
