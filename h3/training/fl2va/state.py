"""Collectively publish and restore training state at a completed generator update."""

import json
import os
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)


class State:
    def __init__(self, model, optimizers, ema):
        self.model, self.optimizers, self.ema = model, optimizers, ema
        self.options = StateDictOptions(ignore_frozen_params=True, strict=False)

    def state_dict(self):
        return {
            "network": get_model_state_dict(self.model, options=self.options),
            "optimizers": get_optimizer_state_dict(self.model, self.optimizers, options=self.options),
            "ema": self.ema,
        }

    def load_state_dict(self, state):
        set_model_state_dict(self.model, state["network"], options=self.options)
        set_optimizer_state_dict(self.model, self.optimizers, state["optimizers"], options=self.options)
        for name, value in self.ema.items():
            value.copy_(state["ema"][name])


def save(path, state, step, identity):
    rank = dist.get_rank()
    if rank == 0:
        path.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    dcp.save({"training": state}, checkpoint_id=path / "tensors")
    kind, words, index, gaussian, cached = np.random.get_state()
    rng = dict(
        cpu=torch.get_rng_state(),
        python=random.getstate(),
        numpy=(kind, torch.from_numpy(words.copy()), index, gaussian, cached),
    )
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state()
    torch.save(rng, path / f"rank-{rank}.pt")
    dist.barrier()
    if rank == 0:
        tmp = path / "manifest.tmp"
        tmp.write_text(json.dumps(dict(version=1, step=step, world=dist.get_world_size(), identity=identity)))
        os.replace(tmp, path / "manifest.json")
    dist.barrier()


def restore(path, state, identity):
    metadata = json.loads((path / "manifest.json").read_text())
    if (metadata["version"], metadata["world"], metadata["identity"]) != (1, dist.get_world_size(), identity):
        raise ValueError("Checkpoint topology, recipe, base model or cache identity changed")
    dcp.load({"training": state}, checkpoint_id=path / "tensors")
    rng = torch.load(path / f"rank-{dist.get_rank()}.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    random.setstate(rng["python"])
    kind, words, index, gaussian, cached = rng["numpy"]
    np.random.set_state((kind, words.numpy(), index, gaussian, cached))
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(rng["cuda"])
    return metadata["step"]
