"""Run paired tracker/generator updates and resume at optimizer boundaries."""

import json
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from nextgan.lora import lora_named_parameters
from nextgan2.options import resolve_options
from nextgan2.tracker import JointVectorTracker
from nextgan2.update import nextgan2_step

from .model import Flash4, Transformer
from .state import State, restore, save


def generator(seed, step, device):
    stream = (seed * (2**61 - 1) ^ step) % 2**63
    return torch.Generator(device=device).manual_seed(stream)


class Training(torch.nn.Module):
    def __init__(self, transformer, options, device, *, production=True):
        super().__init__()
        self.transformer = transformer
        self.transformer.install_adapters(options["lora_rank"], options["lora_alpha"], 42)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.tracker = JointVectorTracker(
                feature_dim=transformer.config.hidden_size,
                condition_dim=transformer.config.text_dim,
                hidden_dim=options["hidden_dim"],
                depth=options["depth"],
                num_heads=options["num_heads"],
                mlp_dim=options["mlp_dim"],
                spectral_norm=options["spectral_norm"],
                max_sequence_length=options["max_sequence_length"],
            ).to(device)
        self.transformer.to(device)
        if production:
            from diffusers.models.transformers.transformer_minimax_h3 import (
                MiniMaxH3Attention,
            )

            for attention in self.transformer.modules():
                if isinstance(attention, MiniMaxH3Attention):
                    attention.set_processor(Flash4())
            self.transformer.enable_gradient_checkpointing()
            precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            for block in self.transformer.transformer_blocks:
                fully_shard(block, mp_policy=precision, reshard_after_forward=True)
            # Input and output modules preserve the checkpoint's individual dtypes.
            for name, module in self.transformer.named_children():
                if name != "transformer_blocks" and any(True for _ in module.parameters()):
                    fully_shard(module)
            fully_shard(self.transformer)
        self.register_buffer("g_updates", torch.zeros((), dtype=torch.long, device=device))
        self.register_buffer("d_updates", torch.zeros_like(self.g_updates))
        self.ema_params = dict(lora_named_parameters(self.transformer))
        self.ema = {k: p.detach().float().clone() for k, p in self.ema_params.items()}
        self.options = options

    def optimizers(self):
        return (
            torch.optim.AdamW(
                self.tracker.parameters(), lr=self.options["critic_learning_rate"], weight_decay=0
            ),
            torch.optim.AdamW(self.ema_params.values(), lr=2e-6, weight_decay=0),
        )

    def update(self, batch, optimizers, step, device):
        context = SimpleNamespace(
            device=device, make_generator=generator, parallel_state=SimpleNamespace(dp_rank=dist.get_rank())
        )
        metrics = {}
        for phase, opt in zip(("critic", "generator"), optimizers, strict=True):
            opt.zero_grad(set_to_none=True)
            result = nextgan2_step(
                self, batch, step, context, phase=phase, extras={"nextgan2": self.options}, seed=42
            )
            if not torch.isfinite(result.loss):
                raise FloatingPointError(f"{phase} loss at step {step}")
            result.loss.backward()
            if phase == "critic":
                for parameter in self.tracker.parameters():
                    if parameter.grad is not None:
                        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                        parameter.grad.div_(dist.get_world_size())
            opt.step()
            with torch.no_grad():
                if phase == "critic":
                    self.d_updates.add_(1)
                else:
                    self.g_updates.add_(1)
                    for name, value in self.ema.items():
                        parameter = self.ema_params[name].detach().float()
                        if step == 0:
                            value.copy_(parameter)
                        else:
                            value.mul_(self.options["ema_decay"]).add_(
                                parameter, alpha=1 - self.options["ema_decay"]
                            )
            metrics[phase] = float(result.loss.detach())
            if phase == "critic":
                metrics["tracker_mse"] = float(result.metrics["tracker_mse"])
        return metrics


def load_model(path, recipe, device):
    torch.manual_seed(42)
    transformer = Transformer.from_pretrained(
        str(path), subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    return Training(transformer, resolve_options(recipe["nextgan2"]), device)


def train(args, model, data, identity, device):
    optimizers = model.optimizers()
    state = State(model, optimizers, model.ema)
    step = restore(args.resume, state, identity) if args.resume else 0
    if not (step == int(model.g_updates) == int(model.d_updates) and step < args.steps <= 10000):
        raise ValueError("Target step must follow the restored generator and tracker counters")
    rank = dist.get_rank()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    for i in range(step, args.steps):
        batch = data.batch(i, rank, device)
        metrics = model.update(batch, optimizers, i, device)
        if rank == 0:
            print(json.dumps(dict(step=i + 1, sample=batch["sample_id"], **metrics)), flush=True)
        if (i + 1) % 250 == 0 or i + 1 == args.steps:
            save(args.output / "checkpoints" / f"{i + 1:05d}", state, i + 1, identity)
        if (i + 1) % 100 == 0:
            from .sample import sample

            for name, demo in data.demos(device):
                sample(model, args.model, demo, args.output / "samples" / name / f"{i + 1:05d}.mp4", device)
