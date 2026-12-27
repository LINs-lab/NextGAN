from __future__ import annotations

from unittest import mock

from third_party.imaginaire.callbacks.every_n import EveryN


class _RecordingEveryN(EveryN):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.trainer = mock.sentinel.trainer
        self.iterations = []

    def every_n_impl(
        self, trainer, model, data_batch, output_batch, loss, iteration
    ) -> None:
        self.iterations.append(iteration)


def test_step_offset_staggers_periodic_callback() -> None:
    callback = _RecordingEveryN(every_n=10, step_offset=3)

    with mock.patch("third_party.imaginaire.callbacks.every_n.distributed.barrier") as barrier:
        for iteration in range(1, 25):
            callback.on_training_step_end(None, {}, {}, None, iteration)

    assert callback.iterations == [3, 13, 23]
    assert barrier.call_count == 3


def test_step_offset_uses_optimizer_steps() -> None:
    callback = _RecordingEveryN(
        every_n=5,
        step_size=2,
        step_offset=1,
        barrier_after_run=False,
    )

    for iteration in range(1, 15):
        callback.on_training_step_end(None, {}, {}, None, iteration)

    assert callback.iterations == [2, 3, 12, 13]
