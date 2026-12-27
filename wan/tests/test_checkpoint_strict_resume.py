from __future__ import annotations

import unittest
import tempfile
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from method.checkpointing.dcp import DistributedCheckpointer, ModelWrapper


class StrictResumeTest(unittest.TestCase):
    def _checkpointer(
        self, *, strict_resume: bool, allow_mismatched_size: bool = False
    ) -> DistributedCheckpointer:
        checkpointer = DistributedCheckpointer.__new__(DistributedCheckpointer)
        checkpointer.strict_resume = strict_resume
        checkpointer.config_checkpoint = SimpleNamespace(
            dcp_allow_mismatched_size=allow_mismatched_size
        )
        return checkpointer

    def test_strict_resume_disables_partial_loading(self) -> None:
        checkpointer = self._checkpointer(strict_resume=True)
        with mock.patch("method.checkpointing.dcp.DefaultLoadPlanner") as planner_cls:
            planner = checkpointer._make_load_planner()

        self.assertIs(planner, planner_cls.return_value)
        planner_cls.assert_called_once_with(allow_partial_load=False)

    def test_non_strict_resume_keeps_partial_loading(self) -> None:
        checkpointer = self._checkpointer(strict_resume=False)
        with mock.patch("method.checkpointing.dcp.DefaultLoadPlanner") as planner_cls:
            planner = checkpointer._make_load_planner()

        self.assertIs(planner, planner_cls.return_value)
        planner_cls.assert_called_once_with(allow_partial_load=True)
        planner.set_partial_channel_weight.assert_called_once_with(False)

    def test_strict_resume_rejects_mismatched_size_mode(self) -> None:
        checkpointer = self._checkpointer(
            strict_resume=True, allow_mismatched_size=True
        )
        with self.assertRaisesRegex(ValueError, "incompatible"):
            checkpointer._make_load_planner()

    def test_model_wrapper_passes_strict_state_dict_option(self) -> None:
        model = nn.Linear(2, 2)
        wrapper = ModelWrapper(model, strict=True)
        state = model.state_dict()

        with mock.patch("method.checkpointing.dcp.set_model_state_dict") as setter:
            wrapper.load_state_dict(state)

        options = setter.call_args.kwargs["options"]
        self.assertTrue(options.strict)

    def test_explicit_load_path_can_override_local_latest_checkpoint(self) -> None:
        checkpointer = DistributedCheckpointer.__new__(DistributedCheckpointer)
        checkpointer.prefer_load_path = True
        checkpointer.load_path = "/checkpoints/requested"
        checkpointer.load_training_state = False
        checkpointer.only_load_scheduler_state = False
        checkpointer.keys_not_to_resume = []
        checkpointer._local_dirname = "/checkpoints/job"

        with mock.patch.object(
            checkpointer,
            "_read_latest_checkpoint_file",
            return_value="iter_000000999",
        ) as read_latest:
            keys, path = checkpointer.keys_to_resume_during_load()

        read_latest.assert_not_called()
        self.assertEqual(keys, {"model"})
        self.assertEqual(path, "/checkpoints/requested")

    def test_default_resume_still_prefers_local_latest_checkpoint(self) -> None:
        checkpointer = DistributedCheckpointer.__new__(DistributedCheckpointer)
        checkpointer.prefer_load_path = False
        checkpointer.load_path = "/checkpoints/requested"
        checkpointer.load_training_state = False
        checkpointer.only_load_scheduler_state = False
        checkpointer.keys_not_to_resume = []
        checkpointer._local_dirname = "/checkpoints/job"

        with mock.patch.object(
            checkpointer,
            "_read_latest_checkpoint_file",
            return_value="iter_000000999",
        ):
            keys, path = checkpointer.keys_to_resume_during_load()

        self.assertEqual(keys, set(checkpointer.KEYS_TO_SAVE))
        self.assertEqual(path, "/checkpoints/job/iter_000000999")

    def test_local_checkpoint_save_failure_is_reported(self) -> None:
        from third_party.imaginaire.utils.checkpointer import Checkpointer

        with tempfile.TemporaryDirectory() as directory:
            checkpointer = Checkpointer.__new__(Checkpointer)
            checkpointer.checkpoint_dir_local = directory
            checkpointer.callbacks = mock.Mock()
            state = {"value": torch.ones(1)}
            with mock.patch(
                "third_party.imaginaire.utils.checkpointer.torch.save",
                side_effect=OSError("disk full"),
            ), self.assertRaisesRegex(OSError, "disk full"):
                checkpointer._save_local(state, "iter_000000001.pt")
            checkpointer.callbacks.on_save_checkpoint_success.assert_not_called()

    def test_dcp_save_failure_does_not_report_success(self) -> None:
        checkpointer = DistributedCheckpointer.__new__(DistributedCheckpointer)
        checkpointer.callbacks = mock.Mock()
        checkpointer._local_dirname = "/checkpoints/job"
        model = mock.Mock()
        optimizer = mock.Mock()
        scheduler = mock.Mock()
        scheduler.state_dict.return_value = {}
        grad_scaler = mock.Mock()
        grad_scaler.state_dict.return_value = {}

        with (
            mock.patch("method.checkpointing.dcp.ModelWrapper") as model_wrapper,
            mock.patch("method.checkpointing.dcp.OptimizerWrapper") as optim_wrapper,
            mock.patch.object(
                checkpointer, "save_state_dict", side_effect=OSError("disk full")
            ),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            model_wrapper.return_value.state_dict.return_value = {}
            optim_wrapper.return_value.state_dict.return_value = {}
            checkpointer.save(model, optimizer, scheduler, grad_scaler, iteration=3)

        checkpointer.callbacks.on_save_checkpoint_success.assert_not_called()
        checkpointer.callbacks.on_save_checkpoint_end.assert_called_once_with(
            model=None, iteration=3
        )

    def test_latest_checkpoint_is_published_only_by_rank_zero(self) -> None:
        checkpointer = DistributedCheckpointer.__new__(DistributedCheckpointer)
        checkpointer._write_latest_checkpoint_file = mock.Mock()

        def gather_errors(output, local_error):
            output[:] = [None, None]

        with (
            mock.patch("method.checkpointing.dcp.torch.distributed.is_initialized", return_value=True),
            mock.patch("method.checkpointing.dcp.torch.distributed.get_rank", return_value=1),
            mock.patch("method.checkpointing.dcp.torch.distributed.get_world_size", return_value=2),
            mock.patch(
                "method.checkpointing.dcp.torch.distributed.all_gather_object",
                side_effect=gather_errors,
            ),
        ):
            checkpointer._publish_latest_checkpoint("iter_000000003")

        checkpointer._write_latest_checkpoint_file.assert_not_called()

    def test_latest_checkpoint_publish_failure_reaches_every_rank(self) -> None:
        checkpointer = DistributedCheckpointer.__new__(DistributedCheckpointer)

        def gather_errors(output, local_error):
            self.assertIsNone(local_error)
            output[:] = ["OSError: disk full", None]

        with (
            mock.patch("method.checkpointing.dcp.torch.distributed.is_initialized", return_value=True),
            mock.patch("method.checkpointing.dcp.torch.distributed.get_rank", return_value=1),
            mock.patch("method.checkpointing.dcp.torch.distributed.get_world_size", return_value=2),
            mock.patch(
                "method.checkpointing.dcp.torch.distributed.all_gather_object",
                side_effect=gather_errors,
            ),
            self.assertRaisesRegex(RuntimeError, "disk full"),
        ):
            checkpointer._publish_latest_checkpoint("iter_000000003")


if __name__ == "__main__":
    unittest.main()


def test_resume_full_native_state_without_parent_fallback(tmp_path):
    from method.checkpointing.dcp import DistributedCheckpointer
    from types import SimpleNamespace as NS
    c=DistributedCheckpointer.__new__(DistributedCheckpointer)
    c.prefer_load_path=True;c.load_path='accepted-parent4000';c.load_training_state=True
    c.only_load_scheduler_state=False;c.keys_not_to_resume=[]
    c._read_latest_checkpoint_file=lambda: (_ for _ in ()).throw(AssertionError('parent stage must select explicit source'))
    keys,path=c.keys_to_resume_during_load()
    assert keys==set(c.KEYS_TO_SAVE) and path=='accepted-parent4000'
    c.prefer_load_path=False;c.load_path=None;c._read_latest_checkpoint_file=lambda:'iter_000004004'
    c.config_job=NS(path_local=str(tmp_path))
    c._local_dirname=str(tmp_path/'checkpoints')
    keys,path=c.keys_to_resume_during_load()
    assert keys==set(c.KEYS_TO_SAVE) and path.endswith('iter_000004004')
