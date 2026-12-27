"""Two local Gloo ranks create a tiny sharded checkpoint; no training or GPU."""

import json
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Shard

from test_export_lora import seal

dist.init_process_group("gloo")
try:
    root = Path(sys.argv[1])
    if dist.get_rank() == 0:
        root.mkdir()
        (root / "optimizer").mkdir()
        (root / "trainer").mkdir()
    dist.barrier()
    mesh = init_device_mesh("cpu", (2,))
    module = "transformer_blocks.0.attn.to_q"
    names = [module + ".lora_A", module + ".lora_B"]
    values = [
        torch.arange(8, dtype=torch.float32).reshape(2, 4),
        torch.arange(12, dtype=torch.float32).reshape(6, 2),
    ]
    raw = {module + ".weight": distribute_tensor(torch.zeros(6, 4), mesh, [Shard(0)])}
    ema = {
        "initialized": torch.tensor(True),
        "num_updates": torch.tensor(7),
        "parameter_names_utf8": torch.tensor(list(json.dumps(names).encode()), dtype=torch.uint8),
    }
    for index, (name, value) in enumerate(zip(names, values)):
        raw[name] = distribute_tensor(value.to(torch.bfloat16), mesh, [Shard(0)])
        ema[f"shadow_{index:05d}"] = distribute_tensor(value + 0.25, mesh, [Shard(0)])
    dcp.save(
        {
            "model": {
                "transformer": raw,
                "ema": ema,
                "g_updates": torch.tensor(7),
                "d_updates": torch.tensor(7),
            }
        },
        checkpoint_id=root / "weights",
    )
    dist.barrier()
    if dist.get_rank() == 0:
        seal(root)
        (root.parent / "config.json").write_text(
            json.dumps(
                {
                    "variant": "ref2va",
                    "model_revision": "test-revision",
                    "nextgan2": {"lora_rank": 2, "lora_alpha": 4.0},
                }
            )
        )
finally:
    dist.destroy_process_group()
