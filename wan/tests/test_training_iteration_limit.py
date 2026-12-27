"""Training must finalize at the restored total budget, before fetching more data."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from method.training import trainer as module


@pytest.mark.parametrize("limit", [8000, 8001])
@pytest.mark.parametrize("offset", [-1, 0, 101])
@pytest.mark.parametrize("cycle_length", [1, 4, 6])
def test_total_budget_finishes_complete_cycle_without_extra_data(monkeypatch, limit, offset, cycle_length):
    start = limit + offset
    trainer = object.__new__(module.VideoTrainer)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(
            memory_format=None, grad_scaler_args={}, distributed_parallelism="fsdp",
            grad_accum_iter=2, run_validation=False, max_iter=limit, timeout_period=0,
        ),
        optimizer=None, scheduler=None, checkpoint=SimpleNamespace(save_iter=100),
    )
    trainer.callbacks = Mock()
    trainer.checkpointer = Mock()
    trainer.checkpointer.load.return_value = start
    model = Mock(training=True, optimizer_dict={}, scheduler_dict={})
    model.to.return_value = model
    model.training_iteration_microbatches.return_value = cycle_length
    model.replay_training_batch.return_value = None
    calls = []

    def step(model_ddp, scaler, batch, *, iteration, grad_accum_iter):
        calls.append((iteration, grad_accum_iter))
        return {}, 0.0, (grad_accum_iter + 1) % cycle_length

    trainer.training_step = step

    def batches():
        for _ in range(cycle_length):
            yield {}
        raise AssertionError("Fetched past the completed training budget")

    prefetcher = Mock(side_effect=lambda *args, **kwargs: batches())
    monkeypatch.setattr(module.misc, "CUDAPrefetcher", prefetcher)
    monkeypatch.setattr(module.torch.amp, "GradScaler", Mock())
    monkeypatch.setattr(module.signal, "alarm", Mock())
    monkeypatch.setattr(module.distributed, "barrier", Mock())
    trainer.train(model, object(), object())

    assert calls == ([(start, i) for i in range(cycle_length)] if start < limit else [])
    assert prefetcher.call_count == (1 if start < limit else 0)
    if start < limit:
        trainer.checkpointer.save.assert_called_once()
        assert trainer.checkpointer.save.call_args.kwargs["iteration"] == limit
        trainer.callbacks.on_training_step_end.assert_called_once()
        assert trainer.callbacks.on_training_step_end.call_args.kwargs["iteration"] == limit
    else:
        trainer.checkpointer.save.assert_not_called()
        trainer.callbacks.on_training_step_end.assert_not_called()
    trainer.callbacks.on_train_end.assert_called_once_with(model, iteration=max(start, limit))
    trainer.checkpointer.finalize.assert_called_once()
    trainer.callbacks.on_app_end.assert_called_once()


@pytest.mark.parametrize("combination", ["internvideo_next_dinov3", "dinov3_vjepa2_videomaev2"])
def test_logistic_14b_saves_then_samples_at_8k(monkeypatch, combination):
    import importlib

    from third_party.imaginaire.lazy_config import instantiate
    from third_party.imaginaire.utils.config_helper import override

    cfg = override(importlib.import_module(
        f"method.configs.experiments.logistic.wan21_14b_{combination}"
    ).make_config())
    assert cfg.trainer.max_iter == 8000
    assert cfg.checkpoint.save_iter == 100
    sample = instantiate(cfg.trainer.callbacks.qualitative_sample)
    assert sample.every_n == 100
    assert not sample.run_at_start and not sample.run_on_resume
    assert sample.sample_steps == (1, 2, 4)
    trainer = object.__new__(module.VideoTrainer)
    trainer.config = cfg
    trainer.callbacks = Mock()
    trainer.checkpointer = Mock()
    trainer.checkpointer.load.return_value = 7999
    model = Mock(training=True, optimizer_dict={}, scheduler_dict={})
    model.to.return_value = model
    model.training_iteration_microbatches.return_value = 3
    model.replay_training_batch.return_value = None
    events = []
    sample.trainer = trainer
    # Exercise real cadence dispatch without loading video assets or CUDA.
    sample._fixed_batch = {}
    sample.every_n_impl = lambda *args: events.append(("sample", args[-1]))
    monkeypatch.setattr(module.distributed, "barrier", Mock())
    for iteration in (1, 99, 100, 101, 7900, 7999):
        sample.on_training_step_end(model, {}, {}, 0.0, iteration)
    assert events == [("sample", 100), ("sample", 7900)]
    events.clear()
    trainer.callbacks.on_training_step_end.side_effect = sample.on_training_step_end
    trainer.checkpointer.save.side_effect = lambda *args, iteration: events.append(("save", iteration))
    trainer.training_step = lambda *args, iteration, grad_accum_iter: (
        {}, 0.0, (grad_accum_iter + 1) % 3
    )
    monkeypatch.setattr(module.misc, "CUDAPrefetcher", lambda *args, **kwargs: iter([{}, {}, {}]))
    monkeypatch.setattr(module.torch.amp, "GradScaler", Mock())
    monkeypatch.setattr(module.signal, "alarm", Mock())
    trainer.train(model, object(), object())
    assert events == [("save", 8000), ("sample", 8000)]
    trainer.checkpointer.finalize.assert_called_once()
    trainer.callbacks.on_train_end.assert_called_once_with(model, iteration=8000)
