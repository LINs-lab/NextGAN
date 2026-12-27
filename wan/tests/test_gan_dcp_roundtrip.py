from __future__ import annotations

import tempfile
import unittest

import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from method.objectives.gan import VideoRepresentationDiscriminator
from method.checkpointing.dcp import ModelWrapper, OptimizerWrapper


class _Representor(nn.Module):
    feat_dim = 4


class _TinyGAN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Linear(4, 4)
        discriminator = VideoRepresentationDiscriminator(
            _Representor(),
            tracker={
                "hidden_dim": 8,
                "time_dim": 8,
                "depth": 1,
                "num_heads": 2,
                "compute_dtype": "float32",
            },
        )
        discriminator.init_tracker(text_dim=6)
        self.discriminators = nn.ModuleList([discriminator])

    def model_dict(self) -> dict[str, nn.Module]:
        return {
            "net": self.net,
            "discriminator": self.discriminators,
        }


def _assert_nested_equal(test: unittest.TestCase, actual, expected) -> None:
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected)
    elif isinstance(expected, dict):
        test.assertEqual(set(actual), set(expected))
        for key in expected:
            _assert_nested_equal(test, actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        test.assertEqual(len(actual), len(expected))
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_nested_equal(test, actual_item, expected_item)
    else:
        test.assertEqual(actual, expected)


class GANDCPRoundTripTest(unittest.TestCase):
    def test_restores_models_optimizers_schedulers_scaler_and_iteration(self) -> None:
        torch.manual_seed(23)
        model = _TinyGAN()
        model_dict = model.model_dict()
        optimizers = {
            "net": torch.optim.AdamW(model.net.parameters(), lr=1.0e-3),
            "discriminator": torch.optim.AdamW(
                model.discriminators.parameters(), lr=2.0e-3
            ),
        }
        schedulers = {
            key: torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 0.9)
            for key, optimizer in optimizers.items()
        }
        scaler = torch.amp.GradScaler("cpu", init_scale=16.0)

        net_loss = model.net(torch.randn(2, 4)).square().mean()
        scaler.scale(net_loss).backward()
        scaler.step(optimizers["net"])
        scaler.update()
        optimizers["net"].zero_grad(set_to_none=True)

        discriminator = model.discriminators[0]
        tokens = torch.randn(2, 4, 4)
        discriminator.normalize(tokens)
        discriminator_loss = discriminator.energy(
            tokens,
            torch.randn(2, 3, 6),
            torch.rand(2),
            None,
            token_grid_shape=(1, 2, 2),
        ).square().mean()
        scaler.scale(discriminator_loss).backward()
        scaler.step(optimizers["discriminator"])
        scaler.update()
        optimizers["discriminator"].zero_grad(set_to_none=True)
        for scheduler in schedulers.values():
            scheduler.step()

        saved_model = {
            key: value.detach().clone()
            for key, value in ModelWrapper(model).state_dict().items()
        }
        saved_optimizers = {
            key: OptimizerWrapper(model_dict[key], optimizer).state_dict()
            for key, optimizer in optimizers.items()
        }
        saved_schedulers = {
            key: scheduler.state_dict() for key, scheduler in schedulers.items()
        }
        saved_scaler = scaler.state_dict()
        iteration = torch.tensor(37)

        state = {
            "model": saved_model,
            "optimizers": saved_optimizers,
            "schedulers": saved_schedulers,
            "trainer": {
                "grad_scaler": saved_scaler,
                "iteration": iteration,
            },
        }
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            dcp.save(state, checkpoint_id=checkpoint_dir)

            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                for buffer in model.buffers():
                    buffer.zero_()
            for optimizer in optimizers.values():
                optimizer.state.clear()
            for scheduler in schedulers.values():
                scheduler.last_epoch = 0
            restored_scaler = torch.amp.GradScaler("cpu", init_scale=2.0)

            load_state = {
                "model": ModelWrapper(model).state_dict(),
                "optimizers": {
                    key: OptimizerWrapper(model_dict[key], optimizer).state_dict()
                    for key, optimizer in optimizers.items()
                },
                "schedulers": {
                    key: scheduler.state_dict()
                    for key, scheduler in schedulers.items()
                },
                "trainer": {
                    "grad_scaler": restored_scaler.state_dict(),
                    "iteration": torch.tensor(0),
                },
            }
            dcp.load(load_state, checkpoint_id=checkpoint_dir)

        ModelWrapper(model, strict=True).load_state_dict(load_state["model"])
        for key, optimizer in optimizers.items():
            OptimizerWrapper(model_dict[key], optimizer).load_state_dict(
                load_state["optimizers"][key]
            )
            schedulers[key].load_state_dict(load_state["schedulers"][key])
        restored_scaler.load_state_dict(load_state["trainer"]["grad_scaler"])

        _assert_nested_equal(
            self,
            ModelWrapper(model).state_dict(),
            saved_model,
        )
        for key, optimizer in optimizers.items():
            _assert_nested_equal(
                self,
                OptimizerWrapper(model_dict[key], optimizer).state_dict(),
                saved_optimizers[key],
            )
            _assert_nested_equal(
                self,
                schedulers[key].state_dict(),
                saved_schedulers[key],
            )
        _assert_nested_equal(self, restored_scaler.state_dict(), saved_scaler)
        self.assertEqual(int(load_state["trainer"]["iteration"]), 37)


if __name__ == "__main__":
    unittest.main()
