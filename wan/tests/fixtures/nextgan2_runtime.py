"""Small CPU assets for production NextGAN2 training and checkpoint tests."""

from types import SimpleNamespace

import torch
from torch import nn

from method.objectives.nextgan2 import NextGAN2Scattering
from method.objectives.parameter_ema import TrainableParameterEMA
from method.models.representation_base import WanRepresentationModel
from method.training.trainer import VideoTrainer
from test_trainer_amp import _Callbacks


class IdentityRepresentor(nn.Module):
    feat_dim = 4
    input_domain = "latent"
    layers = (7,)

    feature_input_signature = ("noisy", (0.0, 1000.0), 1.0)

    def sample_noise_timesteps(self, net, latent):
        return torch.full((latent.shape[0], 1), 500.0, device=latent.device)

    def token_grid_shape(self, latent):
        return tuple(latent.shape[-3:])

    def extract_latent_tokens_for_layers(
        self, net, latent, text, *, layers, requires_grad, **kwargs
    ):
        with torch.set_grad_enabled(requires_grad):
            if "feature_noise" in kwargs:
                sigma = kwargs["timestep"].reshape(-1, 1, 1, 1, 1) / 1000
                latent = (1 - sigma) * latent + sigma * kwargs["feature_noise"]
            value = latent.flatten(2).transpose(1, 2)
            self.observed_features = getattr(self, "observed_features", []) + [
                value.detach().clone()
            ]
            return {
                layer: value if requires_grad else value.detach() for layer in layers
            }


def make_initial_field():
    field = NextGAN2Scattering(
        IdentityRepresentor(),
        tracker=dict(
            hidden_dim=12, time_dim=8, depth=1, num_heads=2, compute_dtype="fp32"
        ),
    )
    field.init_tracker(text_dim=4)
    return field


class TinyVideo(WanRepresentationModel):
    """Asset stubs borrowed by the real NextGAN2 test model."""

    def __init__(self):
        nn.Module.__init__(self)
        self.config = SimpleNamespace(latent_feature_spatial_pool=(1, 1))
        self.fsdp_device_mesh = None
        self.net = nn.Linear(4, 4)
        self.net.text_dim = 4
        self.generator_ema = TrainableParameterEMA(self.net)
        self.matchers = nn.ModuleList([make_initial_field()])
        self.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}
        self.conditioner = nn.Identity()
        self.tokenizer = nn.Identity()
        self.optimizer_dict = {
            "net": torch.optim.AdamW(self.net.parameters(), lr=1e-3),
            "tracker": torch.optim.AdamW(
                self.matchers[0].tracker.parameters(), lr=1e-3
            ),
        }
        self.scheduler_dict = {
            key: torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=lambda step: 1.0
            )
            for key, optimizer in self.optimizer_dict.items()
        }
        self.events = []

    def _prepare_conditioned_batch(self, batch):
        clean = batch["latents"]
        text = batch["text"]
        self.events.append(
            (batch["id"], self.matchers[0].tracker.out_proj.weight.detach().clone())
        )
        return clean, None, None, text, batch["mask"]

    def backward_simulation(self, *args, **kwargs):
        assert kwargs["n_steps"] == 1
        with torch.set_grad_enabled(kwargs["with_grad"]):
            fake = self.net(kwargs["initial_noise"].permute(0, 2, 3, 4, 1)).permute(
                0, 4, 1, 2, 3
            )
        self.events[-1] += (kwargs["initial_noise"].clone(), fake.requires_grad)
        return fake, [torch.full((fake.shape[0], 1), 1000.0)]


def make_trainer():
    trainer = VideoTrainer.__new__(VideoTrainer)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(distributed_parallelism="fsdp", grad_accum_iter=1)
    )
    trainer.callbacks = _Callbacks()
    return trainer


def batch(identifier):
    rng = torch.Generator().manual_seed(1000 + identifier)
    return {
        "id": identifier,
        "latents": torch.randn(2, 4, 2, 2, 2, generator=rng),
        "text": torch.randn(2, 3, 4, generator=rng),
        "mask": torch.tensor([[True, True, False], [True, False, False]]),
    }
