from types import SimpleNamespace
from unittest import mock

import torch
from third_party.imaginaire.utils.callback import IterationLoggerCallback, ProgressBarCallback


def _config(*, logging_iter: int = 1, max_iter: int = 10):
    return SimpleNamespace(
        trainer=SimpleNamespace(logging_iter=logging_iter, max_iter=max_iter, max_val_iter=1)
    )


def test_iteration_logger_includes_all_accumulation_microbatches():
    callback = IterationLoggerCallback()
    callback.config = _config()
    loss = torch.tensor(2.0)

    with (
        mock.patch("third_party.imaginaire.utils.callback.distributed.is_rank0", return_value=True),
        mock.patch(
            "third_party.imaginaire.utils.callback.time.perf_counter",
            side_effect=[0.0, 3.0, 5.0, 9.0],
        ),
        mock.patch("third_party.imaginaire.utils.callback.log.info") as log_info,
    ):
        callback.on_train_start(model=None)
        callback.on_training_step_start(model=None, data={}, iteration=0)
        callback.on_training_step_batch_end(None, {}, {}, loss, iteration=0)
        callback.on_training_step_start(model=None, data={}, iteration=0)
        callback.on_training_step_batch_end(None, {}, {}, loss, iteration=0)
        callback.on_training_step_end(None, {}, {}, loss, iteration=1)

    message = log_info.call_args.args[0]
    assert "average iter time: 7.000000" in message


def test_iteration_logger_reports_gan_losses_separately():
    callback = IterationLoggerCallback()
    callback.config = _config()
    output_batch = {
        "discriminator_loss": torch.tensor(-1.25),
        "generator_loss": torch.tensor(0.75),
    }

    with (
        mock.patch("third_party.imaginaire.utils.callback.distributed.is_rank0", return_value=True),
        mock.patch(
            "third_party.imaginaire.utils.callback.time.perf_counter",
            side_effect=[0.0, 1.0],
        ),
        mock.patch("third_party.imaginaire.utils.callback.log.info") as log_info,
    ):
        callback.on_train_start(model=None)
        callback.on_training_step_start(model=None, data={}, iteration=0)
        callback.on_training_step_batch_end(
            None,
            {},
            output_batch,
            torch.tensor(-0.5),
            iteration=0,
        )
        callback.on_training_step_end(
            None,
            {},
            output_batch,
            torch.tensor(-0.5),
            iteration=1,
        )

    message = log_info.call_args.args[0]
    assert "discriminator loss -1.250000" in message
    assert "generator loss 0.750000" in message
    assert "total loss" not in message


def test_progress_bar_is_disabled_when_stderr_is_not_a_tty():
    callback = ProgressBarCallback()
    callback.config = _config()

    with (
        mock.patch("third_party.imaginaire.utils.callback.distributed.is_rank0", return_value=True),
        mock.patch("third_party.imaginaire.utils.callback.sys.stderr.isatty", return_value=False),
        mock.patch("third_party.imaginaire.utils.callback.tqdm.trange") as trange,
    ):
        callback.on_train_start(model=None, iteration=0)

    assert trange.call_args.kwargs["disable"] is True


def test_gan_logger_preserves_component_order_and_batches_host_reads():
    callback = IterationLoggerCallback()
    callback.config = _config()
    output = {
        "fake_loss_z": torch.tensor([3.0]),
        "fake_loss_a": torch.tensor(2.0, requires_grad=True),
        "discriminator_loss": torch.tensor(-1.25),
        "generator_loss": torch.tensor(0.75),
        "real_loss": torch.tensor([1.0, 2.0]),
        "ignored": torch.tensor(9.0),
        "nextgan_loss_1": torch.tensor(0.5),
        "discriminator_term_1": torch.tensor(0.5),
        "weighted_discriminator_term_1": torch.tensor(1.0),
        "potential_gap": torch.tensor(9.0),
        "grad_penalty": torch.tensor(9.0),
    }
    cpu = torch.Tensor.cpu
    transfers = []

    def read_cpu(tensor):
        assert not tensor.requires_grad
        transfers.append(tensor.numel())
        return cpu(tensor)

    with (
        mock.patch("third_party.imaginaire.utils.callback.distributed.is_rank0", return_value=True),
        mock.patch.object(torch.Tensor, "cpu", read_cpu),
        mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("individual scalar read")),
        mock.patch("third_party.imaginaire.utils.callback.log.info") as log_info,
    ):
        callback.on_train_start(None)
        callback.elapsed_iteration_time = 2.0
        callback.on_training_step_end(None, {}, output, torch.tensor(0.0), iteration=1)

    assert transfers == [5]
    assert log_info.call_args.args[0] == (
        "Iteration: 1, average iter time: 2.000000, "
        "discriminator loss -1.250000, generator loss 0.750000, "
        "nextgan_loss_1 0.500000, "
        "fake_loss_a 2.000000, fake_loss_z 3.000000"
    )


def test_scalar_log_values_preserves_mixed_dtype_precision():
    from third_party.imaginaire.utils.callback import _scalar_log_values

    integer = 2**60 + 1
    precise = 1.000000000001
    values = _scalar_log_values([
        ("integer", torch.tensor(integer, dtype=torch.int64)),
        ("precise", torch.tensor(precise, dtype=torch.float64)),
        ("float", torch.tensor([0.25], dtype=torch.float32, requires_grad=True)),
    ])
    assert values == {"integer": integer, "precise": precise, "float": 0.25}
    assert isinstance(values["integer"], int)


def test_logger_does_not_read_metrics_outside_rank_zero_logging_steps():
    callback = IterationLoggerCallback()
    callback.config = _config(logging_iter=10)
    with mock.patch("third_party.imaginaire.utils.callback.distributed.is_rank0", return_value=True):
        callback.on_train_start(None)
    with (
        mock.patch("third_party.imaginaire.utils.callback.distributed.is_rank0", return_value=True),
        mock.patch("third_party.imaginaire.utils.callback._scalar_log_values") as read_values,
        mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("scalar read")),
        mock.patch("third_party.imaginaire.utils.callback.log.info") as log_info,
    ):
        output = {"discriminator_loss": torch.tensor(1.0), "generator_loss": torch.tensor(2.0)}
        callback.on_training_step_end(None, {}, output, torch.tensor(0.0), iteration=1)
        with mock.patch("third_party.imaginaire.utils.callback.distributed.is_rank0", return_value=False):
            callback.on_training_step_end(None, {}, output, torch.tensor(0.0), iteration=10)
    read_values.assert_not_called()
    log_info.assert_not_called()
