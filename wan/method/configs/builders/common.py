"""Wan components and training facilities shared by representation methods.

This module selects no training objective or method model. Callers supply the
model, optimizer and run identity, then apply their own experiment settings.
"""

from copy import deepcopy

from third_party.imaginaire import config as imaginaire_config
from third_party.imaginaire.callbacks.manual_gc import ManualGarbageCollection
from third_party.imaginaire.lazy_config import PLACEHOLDER, LazyCall as L, LazyDict
from third_party.imaginaire.utils import callback
from method.backbones.lora import LoRAConfig
from method.backbones.vae import Wan2pt1VAEInterface
from method.backbones.wan21 import WanModel
from method.checkpointing.distributed import VideoCheckpointer
from method.configs.defaults.conditioner import TextConditionerNoDropConfig
from method.configs.defaults.scheduler import LambdaLinearSchedulerConfig
from method.configs.pretrained_paths import (
    WAN_1P3B_BASE_DCP, WAN_14B_BASE_DCP, WAN_VAE_PTH,
    WAN_250K_DATASET_ROOT, video_asset_path,
)
from method.data.webdataset import create_dataloader
from method.sampling.callbacks import VideoSampleCallback
from method.training.trainer import VideoTrainer

TRAINING_MAX_ITER = 8000


def make_wan21_components(*, size="1p3b"):
    """Return fresh backbone, conditioning, VAE and LoRA specifications."""
    if size not in {"1p3b", "14b"}:
        raise ValueError("size must be 1p3b or 14b")
    dim, ffn_dim, num_heads, num_layers, pretrained = (
        (1536, 8960, 12, 30, WAN_1P3B_BASE_DCP)
        if size == "1p3b" else (5120, 13824, 40, 40, WAN_14B_BASE_DCP)
    )
    return dict(
        net=L(WanModel)(
            dim=dim,
            eps=1.0e-6,
            ffn_dim=ffn_dim,
            freq_dim=256,
            in_dim=16,
            num_heads=num_heads,
            num_layers=num_layers,
            out_dim=16,
            text_len=512,
            model_type="t2v",
        ),
        tokenizer=L(Wan2pt1VAEInterface)(vae_pth=str(WAN_VAE_PTH)),
        conditioner=deepcopy(TextConditionerNoDropConfig),
        pretrained_dcp=str(pretrained),
        lora=LoRAConfig(enabled=True, rank=256, alpha=256),
    )


def make_videomae_representor():
    """Return the shared VideoMAE input specification without a task head."""
    return dict(
        type="videomae",
        model_path=video_asset_path("representors/VideoMAE/videomae-base"),
        resize_mode="stretch",
    )


def make_training_config(*, model, optimizer, project, name, sample_output_subdir="video_samples"):
    """Assemble the common runtime, preserving the base held-out data split.

The streaming recipes deliberately replace this split and disable validation.
Parallel topology and method-specific settings remain the caller's choice.
"""
    cfg = imaginaire_config.Config(
        model=model,
        optimizer=deepcopy(optimizer),
        scheduler=deepcopy(LambdaLinearSchedulerConfig),
        dataloader_train=L(create_dataloader)(
            tar_path_pattern=f"{WAN_250K_DATASET_ROOT}/shard*.tar",
            exclude_path_patterns=(f"{WAN_250K_DATASET_ROOT}/shard-0096[2-9].tar",),
            batch_size=1,
            num_workers=4,
            shuffle_buffer=1000,
            prefetch_factor=2,
        ),
        dataloader_val=L(create_dataloader)(
            tar_path_pattern=f"{WAN_250K_DATASET_ROOT}/shard-0096[2-9].tar",
            batch_size=1,
            num_workers=1,
            shuffle_buffer=1,
            prefetch_factor=2,
            shuffle_shards=False,
            shuffle_samples=False,
        ),
    )
    cfg.job.project = project
    cfg.job.group = "wan21_1p3b"
    cfg.job.name = name
    cfg.trainer.type = L(VideoTrainer)(config=PLACEHOLDER)
    cfg.trainer.distributed_parallelism = "fsdp"
    cfg.trainer.max_iter = TRAINING_MAX_ITER
    cfg.trainer.logging_iter = 10
    cfg.trainer.validation_iter = 100
    cfg.trainer.max_val_iter = 1
    cfg.trainer.callbacks = LazyDict(
        dict(
            progress_bar=L(callback.ProgressBarCallback)(),
            iteration_logger=L(callback.IterationLoggerCallback)(),
            manual_gc=L(ManualGarbageCollection)(every_n=5),
            qualitative_sample=L(VideoSampleCallback)(
                every_n=100, sample_steps=(1, 2, 4), seed=17_000, fps=16,
                output_subdir=sample_output_subdir,
            ),
        )
    )
    cfg.checkpoint.type = L(VideoCheckpointer)()
    cfg.checkpoint.save_iter = 100
    cfg.checkpoint.load_training_state = True
    cfg.checkpoint.strict_resume = True
    cfg.optimizer.lr = 1.0e-5
    cfg.optimizer.weight_decay = 0.01
    return cfg
