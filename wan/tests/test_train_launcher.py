"""Exercise the shell entry without starting torchrun or using any GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("nodes", [1, 2])
@pytest.mark.parametrize("config", [
    "method/configs/experiments/nextgan2/wan21_1p3b.py",
    "method/configs/experiments/rcm/registry_distill.py",
])
def test_launcher_passes_current_nextgan2_and_rcm_recipes_to_python(tmp_path, config, nodes):
    root = Path(__file__).resolve().parents[1]
    executable = tmp_path / "python"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "print(json.dumps(sys.argv[1:]))\n"
    )
    executable.chmod(0o755)
    env = dict(os.environ)
    env.update(
        PATH=f"{tmp_path}{os.pathsep}{env['PATH']}",
        RCM_DATA_ROOT=str(tmp_path / "assets"),
        IMAGINAIRE_OUTPUT_ROOT=str(tmp_path / "output"),
        NPROC_PER_NODE="4",
        WORLD_SIZE=str(nodes),
        RANK="1" if nodes == 2 else "0",
        MASTER_ADDR="localhost",
        MASTER_PORT="12345",
    )
    result = subprocess.run(
        ["bash", str(root / "scripts/train.sh"), config, "model.config.guidance_scale=1.0"],
        env=env, cwd=tmp_path, text=True, capture_output=True, check=True,
    )
    args = json.loads(result.stdout)
    assert args[:2] == ["-m", "torch.distributed.run"]
    assert "--nproc_per_node=4" in args
    assert args[-4:] == [
        "scripts/train.py", f"--config={config}", "--", "model.config.guidance_scale=1.0",
    ]
    if nodes == 1:
        assert "--standalone" in args
    else:
        assert "--nnodes=2" in args and "--node_rank=1" in args
        assert "--master_addr=localhost" in args and "--master_port=12345" in args
