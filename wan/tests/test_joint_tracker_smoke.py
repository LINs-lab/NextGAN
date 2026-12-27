from __future__ import annotations

import os

import torch
import torch.distributed as dist

from method.objectives.tracker import TextConditionedEnergyTracker, _nextgan_residual


def main() -> None:
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    world = dist.get_world_size()
    cp = world
    torch.manual_seed(1234)
    tracker = TextConditionedEnergyTracker(
        text_dim=4096,
        feat_dim=768,
        hidden_dim=768,
        time_dim=128,
        depth=4,
        num_heads=12,
        compute_dtype="bf16",
        force_math_attention=True,
        context_parallel_backend="ring",
        energy_reduction="sum",
    ).to(device).eval()
    tracker.set_context_parallel_group(dist.group.WORLD)
    with torch.no_grad():
        tracker.out_proj.weight.normal_(std=0.01)
    text = torch.randn(1, 512, 4096, device=device, dtype=torch.bfloat16)
    mask = torch.ones(1, 512, device=device, dtype=torch.bool)
    t = torch.rand(1, device=device, dtype=torch.bfloat16)
    local_video = torch.randn(
        1, 1536 // cp, 768, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    energy = tracker(text, local_video, t, mask, token_grid_shape=(6, 16, 16))
    g = torch.autograd.grad(energy.sum(), local_video, create_graph=True)[0]
    residual, cp_size = _nextgan_residual(
        g, torch.full_like(g, 0.125), tracker, (6, 16, 16)
    )
    loss = cp_size * residual.square().sum() / (1536 * tracker.feat_dim)
    loss.backward()
    assert torch.isfinite(loss).all()
    assert torch.isfinite(local_video.grad).all()
    if dist.get_rank() == 0:
        print(f"JOINT_TRACKER_SMOKE_OK world={world}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
