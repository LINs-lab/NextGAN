"""Actual CPU tracker gradient reduction, shared-batch G and sharded EMA."""

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from method.objectives.parameter_ema import TrainableParameterEMA
from test_nextgan2_video import TinyNextGAN2
from fixtures.nextgan2_runtime import batch, make_trainer


def _distributed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + rendezvous, rank=rank, world_size=2
    )
    try:
        torch.manual_seed(71)
        model = TinyNextGAN2()
        # Exercise the production init/broadcast, not a DDP tracker wrapper.
        model._initialize_trackers()
        model.net = DDP(model.net)
        # The tracker optimizer must reference the freshly initialized module.
        model.optimizer_dict["tracker"] = torch.optim.AdamW(
            model.matchers[0].tracker.parameters(), lr=1e-3
        )
        model.scheduler_dict["tracker"] = torch.optim.lr_scheduler.LambdaLR(
            model.optimizer_dict["tracker"], lr_lambda=lambda _: 1.0
        )
        trainer = make_trainer()
        initial = model.net.module.weight.detach().clone()
        for iteration in range(4):
            torch.manual_seed(100 + rank * 100 + iteration)
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            tracker_batch = batch(2 * iteration + rank * 100)
            _, _, cursor = trainer.training_step(
                model, scaler, tracker_batch, iteration, 0
            )
            assert cursor == 1
            expected_mu = (
                model.matchers[0].representor.observed_features[-2].mean((0, 1))
            )
            dist.all_reduce(expected_mu)
            expected_mu /= 2
            if iteration == 0:
                torch.testing.assert_close(model.matchers[0].mu_ema, expected_mu)
            generator_batch = model.replay_training_batch(cursor)
            output, loss, cursor = trainer.training_step(
                model, scaler, generator_batch, iteration, cursor
            )
            assert (
                cursor == 0
                and torch.isfinite(loss)
                and all(torch.isfinite(v) for v in output.values())
            )
        assert not torch.equal(initial, model.net.module.weight)
        flat = torch.cat(
            [value.detach().float().flatten() for value in model.state_dict().values()]
        )
        gathered = [torch.empty_like(flat) for _ in range(2)]
        dist.all_gather(gathered, flat)
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        assert all(p.grad is None for p in model.parameters())
        # FSDP2 keeps sharded parameters as DTensors. Check shadow updates and
        # swaps preserve their placements without gathering a second full net.
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Shard, distribute_tensor

        mesh = init_device_mesh("cpu", (2,))
        sharded_net = nn.Linear(4, 4)
        sharded_net.weight = nn.Parameter(
            distribute_tensor(sharded_net.weight.detach(), mesh, [Shard(0)])
        )
        sharded_net.bias.requires_grad_(False)
        ema = TrainableParameterEMA(sharded_net, 0.9)
        shadow = getattr(ema, ema._key("weight"))
        assert (
            isinstance(shadow, DTensor)
            and shadow.placements == sharded_net.weight.placements
        )
        initial = sharded_net.weight.full_tensor().detach().clone()
        with torch.no_grad():
            sharded_net.weight.add_(1)
        online = sharded_net.weight.full_tensor().detach().clone()
        ema.update(sharded_net)
        expected = initial.lerp(online, 0.1)
        torch.testing.assert_close(shadow.full_tensor(), expected)
        with torch.inference_mode(), ema.use_weights(sharded_net):
            assert not torch.is_grad_enabled()
            torch.testing.assert_close(sharded_net.weight.full_tensor(), expected)
        torch.testing.assert_close(
            sharded_net.weight.full_tensor(), online, rtol=0, atol=0
        )
    finally:
        dist.destroy_process_group()


def test_two_rank_actual_tracker_reduction_and_generator_sync(tmp_path):
    mp.spawn(
        _distributed_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True
    )
