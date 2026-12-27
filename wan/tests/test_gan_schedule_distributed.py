"""torchrun smoke: real GAN losses/CP/reduction hooks with a tiny FSDP2 G.

Only Wan rollout and representation extraction are replaced by tiny operations;
batch preparation, pooling, noise synchronization, trackers, double backward,
G recomputation, optimizers and training scheduling use production code.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.device_mesh import init_device_mesh

from method.representations.latent_dit import LatentDiTRepresentor
from method.objectives.gan import VideoRepresentationDiscriminator
from method.models.nextgan import GANVideoModel, _DiscriminatorBatchState
from test_gan_schedule import _trainer
from test_trainer_amp import _Scheduler


class _LatentRepresentor(LatentDiTRepresentor):
    def __init__(self):
        super().__init__(layers=(0,), feat_dim=4)

    def token_grid_shape(self, clean):
        return tuple(clean.shape[-3:])


class _TinyDistributedGAN(GANVideoModel):
    def __init__(self, device, dtype, loss_mode, *, sharded=True):
        torch.nn.Module.__init__(self)
        self._pending_tracker_reductions = []
        self._tracker_grad_buffer_pool = {}
        self.device = device
        self.config = SimpleNamespace(
            critic_steps=2, max_simulation_steps=4, loss_mode=loss_mode,
            tracker_context_parallel=True,
            tracker_context_parallel_size=None, latent_feature_spatial_pool=(2, 2),
        )
        self.set_gradient_accumulation_steps(4)
        torch.manual_seed(91)
        self.net = torch.nn.Linear(4, 4).to(device)
        self.net._cp_group = dist.group.WORLD
        if sharded:
            fully_shard(
                self.net, mesh=init_device_mesh("cuda", (dist.get_world_size(),)),
                mp_policy=MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32),
            )
        discriminator = VideoRepresentationDiscriminator(
            _LatentRepresentor(), force_math_attention=True,
            tracker=dict(
                hidden_dim=16, time_dim=8, depth=1, num_heads=4,
                compute_dtype="bfloat16" if dtype == torch.bfloat16 else "float32",
                context_parallel_backend="ring", energy_reduction="sum",
                ring_math_dtype="bfloat16" if dtype == torch.bfloat16 else "float32",
            ),
        )
        discriminator.init_tracker(text_dim=6)
        self.discriminators = torch.nn.ModuleList([discriminator]).to(device)
        tracker = discriminator.tracker
        tracker.set_context_parallel_group(dist.group.WORLD)
        tracker._replicated_grad_parameters = tuple(tracker.parameters())
        self.optimizer_dict = {
            "net": torch.optim.AdamW(self.net.parameters(), lr=1e-3),
            "discriminator": torch.optim.AdamW(tracker.parameters(), lr=1e-3),
        }
        self.scheduler_dict = {key: _Scheduler() for key in self.optimizer_dict}
        self.preparations = []
        self.representation_modes = []

    def get_context_parallel_group(self):
        return dist.group.WORLD

    def _prepare_conditioned_batch(self, batch):
        clean = torch.full((1, 4, 1, 4, 4), batch["batch_id"] / 20, device=self.device)
        text = torch.ones(1, 3, 6, device=self.device)
        return clean, None, None, text, torch.ones(1, 3, dtype=torch.bool, device=self.device)

    def backward_simulation(self, *args, **kwargs):
        self._last_rollout_seed = kwargs["rollout_seed"]
        noise = kwargs["initial_noise"]
        with torch.set_grad_enabled(kwargs["with_grad"]):
            fake = self.net(noise.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        time = torch.rand(1, 1, device=self.device, generator=kwargs["noise_generator"]) * 1000
        artifacts = SimpleNamespace(
            output=fake, trajectory=(time, torch.zeros_like(time)),
            pre_final_latent=noise, final_noise=noise,
        )
        return artifacts if kwargs.get("return_artifacts") else (artifacts.output, artifacts.trajectory)

    def _represent_latent(self, value, text, *, requires_grad, **kwargs):
        self.representation_modes.append(requires_grad)
        with torch.set_grad_enabled(requires_grad):
            noisy, _ = self.discriminators[0].representor._prepare_feature_input(
                self.net, value, kwargs["timestep"], kwargs["feature_noise"],
            )
            tokens = noisy.flatten(2).transpose(1, 2)
        return (tokens if requires_grad else tokens.detach(),)

    def _prepare_gan_batch(self, batch, iteration, **kwargs):
        prepared = super()._prepare_gan_batch(batch, iteration, **kwargs)
        self.preparations.append((batch["batch_id"], kwargs.get("include_real", True), self._last_rollout_seed))
        return prepared


@pytest.fixture(scope="module")
def distributed_device():
    if "RANK" not in os.environ:
        pytest.skip("requires torchrun with GPUs")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    yield device
    dist.destroy_process_group()


@pytest.mark.parametrize("mode,dtype,amp", [
    ("logistic", torch.float32, False),
    ("nextgan", torch.float32, True),
    ("nextgan", torch.bfloat16, False),
])
def test_fsdp_cp_fresh_phases(distributed_device, mode, dtype, amp):
    model = _TinyDistributedGAN(distributed_device, dtype, mode)
    trainer = _trainer(4)
    trainer.config.trainer.grad_clip_enabled = True
    trainer.config.trainer.grad_clip_norm = 1.0
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=8, growth_interval=1)
    cursor = 0
    initial_g = model.net.weight.full_tensor().detach().clone()
    for batch_id in range(1, 25):
        phase = (batch_id - 1) % 12
        if phase == 8:
            frozen_d = {key: value.detach().clone() for key, value in model.discriminators.state_dict().items()}
        _, loss, cursor = trainer.training_step(
            model, scaler, {"batch_id": batch_id}, iteration=(batch_id - 1) // 12,
            grad_accum_iter=cursor,
        )
        assert torch.isfinite(loss)
        assert cursor == batch_id % 12
        if phase < 8:
            assert all(p.grad is None for p in model.net.parameters())
        else:
            assert all(p.grad is None for p in model.discriminators.parameters())
            for key, value in model.discriminators.state_dict().items():
                torch.testing.assert_close(value, frozen_d[key], atol=0, rtol=0)
        if (phase + 1) % 4 == 0:
            assert not model._pending_tracker_reductions
    assert model.scheduler_dict["discriminator"].steps == 4
    assert model.scheduler_dict["net"].steps == 2
    assert not torch.equal(initial_g, model.net.weight.full_tensor())
    assert len(set(seed for _, _, seed in model.preparations)) == 24
    # The ranks share CP samples/seeds, not independent data-parallel samples.
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, model.preparations)
    assert all(value == gathered[0] for value in gathered)
    assert [real for _, real, _ in model.preparations] == ([True] * 8 + [False] * 4) * 2
    assert model.representation_modes == ([False, False] * 8 + [True] * 4) * 2
    for parameter in model.discriminators.parameters():
        reference = parameter.detach().clone()
        dist.broadcast(reference, src=0)
        torch.testing.assert_close(parameter, reference, atol=0, rtol=0)
    dist.barrier()


def test_fsdp_schedule_gradients_match_manual_gan_loop(distributed_device):
    """Compare actual update gradients with an explicit unsharded K-D/1-G loop."""
    model = _TinyDistributedGAN(distributed_device, torch.float32, "nextgan")
    reference = _TinyDistributedGAN(
        distributed_device, torch.float32, "nextgan", sharded=False
    )
    with torch.no_grad():
        for actual, expected in zip(model.net.parameters(), reference.net.parameters()):
            expected.copy_(actual.full_tensor())
    reference.discriminators.load_state_dict(model.discriminators.state_dict())
    trainer = _trainer(4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    captured = []

    def before_step(model, optimizer, *args, **kwargs):
        captured.clear()
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is not None and hasattr(gradient, "full_tensor"):
                    gradient = gradient.full_tensor()
                captured.append(None if gradient is None else gradient.detach().clone())

    trainer.callbacks.on_before_optimizer_step = before_step
    cursor = 0
    for batch_id in range(1, 25):
        phase = (batch_id - 1) % 12
        is_d = phase < 8
        batch = {"batch_id": batch_id}
        torch.manual_seed(5000 + batch_id)
        _, _, cursor = trainer.training_step(
            model, scaler, batch, iteration=(batch_id - 1) // 12, grad_accum_iter=cursor
        )
        torch.manual_seed(5000 + batch_id)
        # Deliberately do not use the production closure factory/scheduler here.
        prepared = _DiscriminatorBatchState(*reference._prepare_gan_batch(
            batch, (batch_id - 1) // 12, include_real=is_d,
            with_generator_graph=not is_d,
        ))
        if is_d:
            loss = reference._compute_discriminator_step(batch, 0, prepared_batch=prepared)[1]
        else:
            loss = reference._compute_generator_step(prepared.generator_state)[1]
        (loss / 4).backward()
        boundary = (phase + 1) % 4 == 0
        key = "discriminator" if is_d else "net"
        reference.on_after_backward(optimizer_key=key, sync_gradients=boundary)
        if boundary:
            reference.wait_for_pending_tracker_reductions()
            optimizer = reference.optimizer_dict[key]
            parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
            if not is_d:
                for parameter in parameters:
                    dist.all_reduce(parameter.grad)
                    parameter.grad.div_(dist.get_world_size())
            for actual, parameter in zip(captured, parameters):
                if actual is None:
                    assert parameter.grad is None
                else:
                    torch.testing.assert_close(actual, parameter.grad, atol=3e-5, rtol=3e-4)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    assert cursor == 0
    for actual, expected in zip(model.net.parameters(), reference.net.parameters()):
        torch.testing.assert_close(actual.full_tensor(), expected, atol=3e-6, rtol=3e-5)
    dist.barrier()
