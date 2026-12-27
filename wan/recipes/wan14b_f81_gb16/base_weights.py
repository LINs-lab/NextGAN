"""Compare the logical Wan initialization across PyTorch DCP shard layouts."""

import hashlib
import json
from math import prod

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner


def tensor_fingerprint(path):
    reader = dcp.FileSystemReader(path)
    entries = reader.read_metadata().state_dict_metadata
    inventory = []
    batch = {}
    batch_bytes = 0

    def read_batch():
        dcp.load(batch, storage_reader=reader, planner=DefaultLoadPlanner(flatten_state_dict=False))
        for name, tensor in batch.items():
            raw = tensor.reshape(-1).view(torch.uint8).numpy()
            inventory.append(
                [name, str(tensor.dtype), list(tensor.shape), hashlib.sha256(raw).hexdigest()]
            )
        batch.clear()

    for name, entry in sorted(entries.items()):
        if not isinstance(entry, dcp.TensorStorageMetadata):
            raise ValueError(f"Unexpected non-tensor Wan base state: {name}")
        size = prod(entry.size) * entry.properties.dtype.itemsize
        if batch and batch_bytes + size > 512 * 1024**2:
            read_batch()
            batch_bytes = 0
        batch[name] = torch.empty(entry.size, dtype=entry.properties.dtype, device="cpu")
        batch_bytes += size
    if batch:
        read_batch()
    return hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()
