from types import SimpleNamespace
from unittest import mock

import third_party.imaginaire.config as config_module
import pytest
import torch
from third_party.imaginaire.config import CheckpointConfig
from third_party.imaginaire.utils import checkpointer as checkpointer_module
from third_party.imaginaire.utils import distributed, misc
from third_party.imaginaire.utils.easy_io.handlers.jsonl_handler import JsonlHandler
from method.training.callbacks.iter_speed import IterSpeed
from method.training.callbacks.wandb_log import WandbCallback


def test_iter_speed_has_no_forced_warmup_synchronization():
    callback = IterSpeed(every_n=10)
    callback.trainer = None

    with mock.patch.object(torch.cuda, "synchronize") as synchronize:
        callback.on_training_step_end(
            model=None,
            data_batch={},
            output_batch={},
            loss=torch.tensor(1.0),
            iteration=1,
        )

    synchronize.assert_not_called()


def test_wandb_callback_batches_unstable_count_reduction():
    callback = WandbCallback()
    callback.config = SimpleNamespace(
        job=SimpleNamespace(wandb_mode="online"),
        trainer=SimpleNamespace(logging_iter=1),
    )
    callback.trainer = SimpleNamespace(
        sample_counter=1,
    )
    model = mock.Mock(is_image_batch=mock.Mock(return_value=False))

    with (
        mock.patch("method.training.callbacks.wandb_log.dist.all_reduce") as all_reduce,
        mock.patch("method.training.callbacks.wandb_log.distributed.is_rank0", return_value=True),
        mock.patch("method.training.callbacks.wandb_log.wandb.run", None),
        mock.patch("method.training.callbacks.wandb_log.wandb.log") as wandb_log,
    ):
        callback.on_training_step_end(
            model,
            {},
            {},
            torch.tensor(float("nan")),
            iteration=1,
        )

    all_reduce.assert_called_once()
    wandb_log.assert_not_called()
    assert callback.video_unstable_count == 0


@pytest.mark.parametrize("is_image_batch", [False, True])
@pytest.mark.parametrize("has_run", [False, True])
@pytest.mark.parametrize("value", [2.0, float("nan"), float("inf"), float("-inf")])
def test_disabled_wandb_skips_statistics_and_preserves_loss_diagnostics(is_image_batch, has_run, value):
    callback = WandbCallback()
    callback.config = SimpleNamespace(
        job=SimpleNamespace(wandb_mode="disabled"),
        trainer=SimpleNamespace(logging_iter=2),
    )
    callback.trainer = SimpleNamespace(sample_counter=20)
    model = mock.Mock(is_image_batch=mock.Mock(return_value=is_image_batch))
    input_tensor = torch.tensor(value, requires_grad=True)
    loss = input_tensor * 3
    original_loss = loss.detach().clone()
    expected_gradient = torch.autograd.grad(loss, input_tensor, retain_graph=True)[0]
    rng_state = torch.random.get_rng_state()

    with (
        mock.patch.object(callback.train_image_log, "update") as image_update,
        mock.patch.object(callback.train_video_log, "update") as video_update,
        mock.patch.object(callback.final_loss_log, "update") as final_update,
        mock.patch("method.training.callbacks.wandb_log.dist.all_reduce") as all_reduce,
        # A disabled W&B run still exists on rank 0. Its presence must not
        # re-enable aggregation when the shared configuration disables it.
        mock.patch("method.training.callbacks.wandb_log.wandb.run", object() if has_run else None),
        mock.patch("method.training.callbacks.wandb_log.wandb.log") as wandb_log,
        mock.patch("method.training.callbacks.wandb_log.easy_io.dump") as dump,
        mock.patch("method.training.callbacks.wandb_log.log.critical") as critical,
    ):
        for iteration in (1, 2):
            callback.on_training_step_end(model, {}, {}, loss, iteration=iteration)

    image_update.assert_not_called()
    video_update.assert_not_called()
    final_update.assert_not_called()
    all_reduce.assert_not_called()
    wandb_log.assert_not_called()
    dump.assert_not_called()
    assert callback.img_unstable_count == callback.video_unstable_count == 0
    for record in (callback.train_image_log, callback.train_video_log, callback.final_loss_log):
        assert record.loss == 0
        assert record.iteration_count == 0
    if torch.isfinite(original_loss):
        critical.assert_not_called()
    else:
        assert critical.call_args_list == [
            mock.call(
                f"Unstable loss {loss} at iteration {iteration} with is_image_batch: {is_image_batch}",
                rank0_only=False,
            )
            for iteration in (1, 2)
        ]
    torch.testing.assert_close(loss, original_loss, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(torch.random.get_rng_state(), rng_state, rtol=0, atol=0)
    assert input_tensor.grad is None
    loss.backward()
    torch.testing.assert_close(input_tensor.grad, expected_gradient, rtol=0, atol=0)


@pytest.mark.parametrize("is_rank0", [False, True])
@pytest.mark.parametrize(
    ("wandb_mode", "save_s3"),
    [("online", False), ("offline", False), ("online", True), ("offline", True), ("disabled", True)],
)
def test_wandb_recording_preserves_payload_intervals_and_collectives(wandb_mode, save_s3, is_rank0):
    callback = WandbCallback(
        logging_iter_multipler=2,
        save_logging_iter_multipler=2,
        save_s3=save_s3,
    )
    callback.config = SimpleNamespace(
        job=SimpleNamespace(wandb_mode=wandb_mode),
        trainer=SimpleNamespace(logging_iter=2),
    )
    callback.trainer = SimpleNamespace(sample_counter=0)
    model = mock.Mock(is_image_batch=mock.Mock(side_effect=lambda batch: batch["is_image"]))
    reductions = []

    def capture_reduction(tensor, *, op):
        reductions.append((tensor.detach().clone(), op))

    expected_payloads = [
        {
            "train@2/image_loss": 2.0,
            "train@2/video_loss": 5.0,
            "train@2/loss": 4.0,
            "train@2/img_unstable_count": 1,
            "train@2/video_unstable_count": 0,
            "iteration": 4,
            "sample_counter": 40,
        },
        {
            "train@2/image_loss": 9.0,
            "train@2/video_loss": 12.0,
            "train@2/loss": 10.0,
            "train@2/img_unstable_count": 0,
            "train@2/video_unstable_count": 1,
            "iteration": 8,
            "sample_counter": 80,
        },
    ]
    with (
        mock.patch("method.training.callbacks.wandb_log.dist.all_reduce", side_effect=capture_reduction),
        mock.patch("method.training.callbacks.wandb_log.distributed.is_rank0", return_value=is_rank0),
        # Only rank 0 owns a W&B run, but every rank must still reduce.
        mock.patch("method.training.callbacks.wandb_log.wandb.run", object() if is_rank0 else None),
        mock.patch("method.training.callbacks.wandb_log.wandb.log") as wandb_log,
        mock.patch("method.training.callbacks.wandb_log.easy_io.dump") as dump,
        mock.patch("method.training.callbacks.wandb_log.log.critical") as critical,
    ):
        for iteration, value in enumerate([2.0, 4.0, float("nan"), 6.0, 8.0, float("nan"), 10.0, 12.0], 1):
            callback.trainer.sample_counter = iteration * 10
            callback.on_training_step_end(
                model,
                {"is_image": iteration % 2 == 1},
                {},
                torch.tensor(value),
                iteration=iteration,
            )
            assert len(reductions) == (iteration // 4) * 4
            assert wandb_log.call_count == (iteration // 4 if is_rank0 else 0)
            assert dump.call_count == int(is_rank0 and save_s3 and iteration == 8)

    assert critical.call_args_list == [
        mock.call("Unstable loss nan at iteration 3 with is_image_batch: True", rank0_only=False),
        mock.call("Unstable loss nan at iteration 6 with is_image_batch: False", rank0_only=False),
    ]
    expected_reductions = [
        (torch.tensor(value), torch.distributed.ReduceOp.AVG)
        for value in (2.0, 5.0, 4.0)
    ] + [(torch.tensor([1, 0]), torch.distributed.ReduceOp.SUM)] + [
        (torch.tensor(value), torch.distributed.ReduceOp.AVG)
        for value in (9.0, 12.0, 10.0)
    ] + [(torch.tensor([0, 1]), torch.distributed.ReduceOp.SUM)]
    assert len(reductions) == len(expected_reductions)
    for (actual, actual_op), (expected, expected_op) in zip(reductions, expected_reductions):
        assert actual_op == expected_op
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert wandb_log.call_args_list == (
        [mock.call(payload, step=payload["iteration"]) for payload in expected_payloads]
        if is_rank0 else []
    )
    assert dump.call_args_list == (
        [mock.call(expected_payloads[1], "s3://rundir/wandb_loss_log@2/Train_Iter000000008.json")]
        if is_rank0 and save_s3 else []
    )
    assert callback.img_unstable_count == callback.video_unstable_count == 0
    for record in (callback.train_image_log, callback.train_video_log, callback.final_loss_log):
        assert record.loss == 0
        assert record.iteration_count == 0


def test_seed_logging_is_rank_zero_only():
    with (
        mock.patch("third_party.imaginaire.utils.misc.distributed.get_rank", return_value=3),
        mock.patch("third_party.imaginaire.utils.misc.distributed.is_rank0", return_value=False),
        mock.patch("third_party.imaginaire.utils.misc.log.info") as log_info,
    ):
        misc.set_random_seed(10, by_rank=True)

    log_info.assert_not_called()
    assert torch.initial_seed() == 13


def test_jsonl_handler_has_no_filesystem_side_effects():
    handler = JsonlHandler()
    assert handler.dump_to_str([{"value": 1}, {"value": 2}]) == (
        '{"value": 1}\n{"value": 2}'
    )


def test_dead_config_fields_are_not_exposed():
    assert not hasattr(config_module, "JITConfig")
    assert not hasattr(config_module, "NVTXConfig")
    assert not hasattr(config_module, "ObjectStoreConfig")

    checkpoint = CheckpointConfig()
    for field in (
        "jit",
        "verbose",
        "broadcast_via_filesystem",
        "load_ema_to_reg",
        "save_to_object_store",
        "load_from_object_store",
    ):
        assert not hasattr(checkpoint, field)


def test_dead_public_helpers_are_not_exposed():
    assert not hasattr(misc, "NVTXRangeContext")
    assert not hasattr(checkpointer_module, "load_checkpoint")
    assert not hasattr(WandbCallback, "log_to_wandb")
    for helper in ("is_local_rank0", "rank0_first", "dist_reduce_tensor"):
        assert not hasattr(distributed, helper)


def test_recipe_defaults_survive_redundant_assignment_cleanup():
    from method.configs.builders.logistic_streaming import (
        make_config as make_logistic_streaming,
    )
    from method.configs.experiments.tbsm.wan21_1p3b_videomae import make_config as make_tbsm


    streaming = make_logistic_streaming()
    assert streaming.trainer.cudnn.benchmark is True
    assert streaming.checkpoint.load_path == ""

    tbsm = make_tbsm()
    assert tbsm.trainer.grad_accum_iter == 1
    assert tbsm.trainer.cudnn.benchmark is True


def test_default_wandb_group_uses_one_loss_logger():
    from hydra.core.config_store import ConfigStore
    from method.configs.experiments.rcm.defaults.callbacks import WANDB_CALLBACK, register_callbacks

    register_callbacks()
    configured = ConfigStore.instance().load("callbacks/wandb.yaml").node
    assert list(WANDB_CALLBACK) == ["wandb"]
    assert list(configured) == ["wandb"]
    assert configured.wandb.logging_iter_multipler == 1


def test_wandb_optimizer_logging_requires_an_active_run():
    callback = WandbCallback()
    callback.config = SimpleNamespace(
        job=SimpleNamespace(wandb_mode="online"),
        trainer=SimpleNamespace(logging_iter=10),
    )
    callback.trainer = SimpleNamespace(sample_counter=20)
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.01, "weight_decay": 0.1}])
    with (
        mock.patch("method.training.callbacks.wandb_log.distributed.is_rank0", return_value=True),
        mock.patch("method.training.callbacks.wandb_log.wandb.run", None),
        mock.patch("method.training.callbacks.wandb_log.wandb.log") as wandb_log,
    ):
        callback.on_before_optimizer_step(None, optimizer, None, None, iteration=10)
        wandb_log.assert_not_called()
        with mock.patch("method.training.callbacks.wandb_log.wandb.run", object()):
            callback.on_before_optimizer_step(None, optimizer, None, None, iteration=10)
    wandb_log.assert_called_once_with(
        {"sample_counter": 20, "optim/lr_0": 0.01, "optim/weight_decay_0": 0.1}, step=10,
    )


def test_validation_loss_is_reported_without_an_active_wandb_run():
    callback = WandbCallback()
    callback.config = SimpleNamespace(
        job=SimpleNamespace(wandb_mode="disabled"),
        trainer=SimpleNamespace(logging_iter=10),
    )
    callback._val_cache = {"loss": torch.tensor(12.0), "sample_size": torch.tensor(4)}
    with (
        mock.patch("method.training.callbacks.wandb_log.dist.all_reduce") as all_reduce,
        mock.patch("method.training.callbacks.wandb_log.distributed.is_rank0", return_value=True),
        mock.patch("method.training.callbacks.wandb_log.wandb.run", None),
        mock.patch("method.training.callbacks.wandb_log.wandb.log") as wandb_log,
        mock.patch("method.training.callbacks.wandb_log.log.info") as log_info,
    ):
        callback.on_validation_end(None, iteration=10)
    assert all_reduce.call_count == 2
    log_info.assert_called_once_with("Validation loss (iteration 10): 3.0")
    wandb_log.assert_not_called()


def test_iter_speed_logs_without_a_default_barrier():
    callback = IterSpeed(every_n=10)
    callback.trainer = None
    with (
        mock.patch("third_party.imaginaire.callbacks.every_n.distributed.barrier") as barrier,
        mock.patch("method.training.callbacks.iter_speed.time.time", side_effect=[10.0, 30.0]),
        mock.patch("method.training.callbacks.iter_speed.wandb.run", None),
        mock.patch("method.training.callbacks.iter_speed.log.info") as log_info,
        mock.patch("third_party.imaginaire.utils.distributed.is_rank0", return_value=True),
    ):
        for iteration in (10, 20):
            callback.on_training_step_end(None, {}, {}, torch.tensor(1.5), iteration)
    barrier.assert_not_called()
    log_info.assert_called_once_with("20 : iter_speed 2.00 seconds per iteration | Loss: 1.5000")


def test_iter_speed_preserves_an_explicit_barrier_request():
    callback = IterSpeed(every_n=10, barrier_after_run=True)
    callback.trainer = None
    with (
        mock.patch("third_party.imaginaire.callbacks.every_n.distributed.barrier") as barrier,
        mock.patch("third_party.imaginaire.utils.distributed.is_rank0", return_value=False),
    ):
        callback.on_training_step_end(None, {}, {}, torch.tensor(1.0), iteration=10)
    barrier.assert_called_once()


def test_iter_speed_preserves_positional_barrier_arguments():
    assert IterSpeed(10, 1, 0, True).barrier_after_run is True
    assert IterSpeed(10, 1, 0, False).barrier_after_run is False
