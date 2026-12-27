"""Exercise the public checkpointer through save, continuation and EMA sampling."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from method.objectives.parameter_ema import TrainableParameterEMA
from method.checkpointing.distributed import VideoCheckpointer
from method.configs.builders.nextgan2 import make_config
from method.models.nextgan2 import NextGAN2VideoModel
from method.models.representation_base import WanRepresentationModel
from scripts.preflight import prepare_checkpoint_inference
from test_nextgan2_video import TinyNextGAN2, run_cycle


@pytest.fixture
def single_rank_dcp(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group("gloo", rank=0, world_size=1,
                            init_method=(tmp_path / "rendezvous").as_uri(),
                            timeout=timedelta(seconds=30))
    try:
        yield
    finally:
        dist.destroy_process_group()


def assert_same(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_same(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_same(left, right)
    else:
        assert actual == expected


def three_fields(model):
    import copy

    template = model.matchers[0]
    model.matchers = torch.nn.ModuleList([copy.deepcopy(template) for _ in range(3)])
    for field, layer in zip(model.matchers, (7, 11, 15), strict=True):
        field.representor.layers = (layer,)
    model.optimizer_dict["tracker"] = torch.optim.AdamW(model.matchers.parameters(), lr=1e-3)
    model.scheduler_dict["tracker"] = torch.optim.lr_scheduler.LambdaLR(
        model.optimizer_dict["tracker"], lr_lambda=lambda _: 1.0
    )
    return model


class NativeSamplingTiny(TinyNextGAN2):
    # TinyNextGAN2 substitutes training rollouts. For sampling, exercise the
    # actual inherited EMA dispatch with only the underlying Wan call replaced.
    backward_simulation = NextGAN2VideoModel.backward_simulation


@pytest.mark.parametrize("pool", [1, 2])
@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("amp", [False, True])
def test_public_dcp_training_resume_and_model_only_ema_sampling(
    single_rank_dcp, tmp_path, monkeypatch, accumulation, amp, pool,
):
    import copy

    torch.manual_seed(371)
    original = three_fields(TinyNextGAN2())
    original.config.latent_feature_spatial_pool = (pool, pool)
    for iteration in range(2):
        run_cycle(original, iteration, accumulation=accumulation, amp=amp)
    cfg = make_config()
    job = SimpleNamespace(path_local=str(tmp_path / "job"))
    checkpointer = VideoCheckpointer(cfg.checkpoint, job)
    scaler = torch.amp.GradScaler("cpu", init_scale=64., growth_interval=7)
    checkpoint_state = copy.deepcopy(original.state_dict())
    checkpointer.save(original, original.optimizer_dict, original.scheduler_dict, scaler, iteration=2)
    checkpoint_dir = Path(checkpointer.save_dirname) / "iter_000000002"
    assert (checkpoint_dir.parent / "latest_checkpoint.txt").read_text().strip() == checkpoint_dir.name
    assert {p.name for p in checkpoint_dir.iterdir()} == {
        "model", "optim_net", "optim_tracker", "scheduler_net", "scheduler_tracker", "trainer"}

    # Automatic latest resume must restore all native components, not merely
    # the model weights or the checkpoint's outer iteration number.
    restored = three_fields(TinyNextGAN2())
    restored.config.latent_feature_spatial_pool = (pool, pool)
    restored_scaler = torch.amp.GradScaler("cpu", init_scale=2., growth_interval=99)
    iteration = checkpointer.load(restored, restored.optimizer_dict, restored.scheduler_dict, restored_scaler)
    assert iteration == 2 and not restored._shared_batches
    assert_same(restored.state_dict(), checkpoint_state)
    assert_same(restored_scaler.state_dict(), scaler.state_dict())
    for key in original.optimizer_dict:
        assert_same(restored.optimizer_dict[key].state_dict(), original.optimizer_dict[key].state_dict())
        assert_same(restored.scheduler_dict[key].state_dict(), original.scheduler_dict[key].state_dict())

    # Native DCP does not save RNG/data cursor. Align the next inputs/RNG
    # explicitly to isolate whether model/Adam/scheduler/EMA restoration is exact.
    rng = torch.get_rng_state()
    expected_metrics = run_cycle(original, iteration, accumulation=accumulation, amp=amp)
    torch.set_rng_state(rng)
    actual_metrics = run_cycle(restored, iteration, accumulation=accumulation, amp=amp)
    assert_same(actual_metrics, expected_metrics)
    assert_same(restored.state_dict(), original.state_dict())
    for key in original.optimizer_dict:
        assert_same(restored.optimizer_dict[key].state_dict(), original.optimizer_dict[key].state_dict())
        assert_same(restored.scheduler_dict[key].state_dict(), original.scheduler_dict[key].state_dict())

    # Explicit inference paths take precedence over a newer job-local pointer.
    # Training exclusions and scheduler-only flags must not suppress model/EMA.
    (checkpoint_dir.parent / "latest_checkpoint.txt").write_text("iter_000000999\n")
    cfg.checkpoint.keys_not_to_resume = ["model"]
    cfg.checkpoint.only_load_scheduler_state = True
    prepare_checkpoint_inference(cfg, checkpoint_dir, num_frames=81)
    infer_cp = VideoCheckpointer(cfg.checkpoint, job)
    assert infer_cp.keys_to_resume_during_load() == ({"model"}, str(checkpoint_dir))
    loaded = []
    reader = infer_cp.get_storage_reader
    def observe_reader(path):
        loaded.append(Path(path).name)
        return reader(path)
    monkeypatch.setattr(infer_cp, "get_storage_reader", observe_reader)
    inference = three_fields(NativeSamplingTiny()).eval()
    inference.config.latent_feature_spatial_pool = (pool, pool)
    with monkeypatch.context() as lifecycle:
        # Replace only the GPU/Wan conversion; exercise the real EMA reset in
        # on_train_start, in the same order used by both sampling entry points.
        lifecycle.setattr(WanRepresentationModel, "on_train_start", lambda *_args, **_kwargs: None)
        inference.on_train_start()
    assert inference.generator_ema.updates.item() == 0 and not inference.training
    assert infer_cp.load(inference) == 0
    assert loaded == ["model"]
    assert_same(inference.state_dict(), checkpoint_state)
    assert all(not optimizer.state for optimizer in inference.optimizer_dict.values())

    def sample_backbone(self, *args, **kwargs):
        return self.net(kwargs["initial_noise"]), []
    monkeypatch.setattr(WanRepresentationModel, "backward_simulation", sample_backbone)
    noise = torch.randn(2, 4)
    raw_weights = copy.deepcopy(inference.net.state_dict())
    generated, _ = inference.backward_simulation(None, None, noise.shape, with_grad=False, initial_noise=noise)
    shadow = inference.generator_ema
    ema_weight = getattr(shadow, TrainableParameterEMA._key("weight"))
    ema_bias = getattr(shadow, TrainableParameterEMA._key("bias"))
    torch.testing.assert_close(generated, torch.nn.functional.linear(noise, ema_weight, ema_bias))
    assert not torch.equal(generated, inference.net(noise))
    assert_same(inference.net.state_dict(), raw_weights)
    assert_same(inference.state_dict(), checkpoint_state)

    def failed_backbone(*_args, **_kwargs):
        raise RuntimeError("sample failed")
    monkeypatch.setattr(WanRepresentationModel, "backward_simulation", failed_backbone)
    with pytest.raises(RuntimeError, match="sample failed"):
        inference.backward_simulation(with_grad=False)
    assert_same(inference.net.state_dict(), raw_weights)


@pytest.mark.parametrize("missing_key", [
    "generator_ema.updates", "matchers.0.mu_ema", "matchers.1.mu_ema", "matchers.2.mu_ema", "nextgan2_version",
])
def test_public_dcp_inference_rejects_missing_ema_statistics_or_version(
    single_rank_dcp, tmp_path, missing_key,
):
    from method.checkpointing.dcp import ModelWrapper
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.api import CheckpointException

    source = three_fields(TinyNextGAN2())
    state = ModelWrapper(source).state_dict()
    del state[missing_key]
    checkpoint_dir = tmp_path / "incomplete-checkpoint"
    dcp.save(state, checkpoint_id=checkpoint_dir / "model")
    cfg = make_config()
    prepare_checkpoint_inference(cfg, checkpoint_dir, num_frames=81)
    checkpointer = VideoCheckpointer(
        cfg.checkpoint, SimpleNamespace(path_local=str(tmp_path / "other-job")))
    with pytest.raises(CheckpointException, match="Missing key"):
        checkpointer.load(three_fields(NativeSamplingTiny()).eval())
