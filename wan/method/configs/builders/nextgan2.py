"""Independent F81 feature-space NextGAN2 construction.

No experiment, GAN, F33, clean-feature or cluster-specific recipe is imported here.
Resource defaults reproduce the shared-noise 32-GPU layouts; CLI overrides can
adjust parallelism together with accumulation while preserving global batch.
"""

from copy import deepcopy

from third_party.imaginaire import config as imaginaire_config
from third_party.imaginaire.callbacks.manual_gc import ManualGarbageCollection
from third_party.imaginaire.lazy_config import PLACEHOLDER, LazyCall as L, LazyDict
from third_party.imaginaire.utils import callback
from method.backbones.lora import LoRAConfig
from method.sampling.callbacks import VideoSampleCallback
from method.checkpointing.distributed import VideoCheckpointer
from method.configs.defaults.conditioner import TextConditionerNoDropConfig
from method.configs.defaults.optimizer import FusedAdamWConfig
from method.configs.defaults.scheduler import LambdaLinearSchedulerConfig
from method.configs.builders.common import TRAINING_MAX_ITER
from method.configs.builders.representors import (
    make_internvideo_next_dinov3_discriminators,
    make_dinov3_vjepa2_videomaev2_discriminators,
)
from method.configs.pretrained_paths import (
    WAN_1P3B_BASE_DCP, WAN_14B_BASE_DCP, WAN_VAE_PTH,
    WAN_NEGATIVE_EMBEDDING, WAN_250K_DATASET_ROOT,
)
from method.data.full81 import create_full81_dataloader
from method.models.nextgan2 import NextGAN2VideoConfig, NextGAN2VideoModel
from method.backbones.wan21 import WanModel
from method.backbones.vae import Wan2pt1VAEInterface
from method.training.trainer import VideoTrainer
from method.runtime.selective_activation_checkpoint import SACConfig


def make_config(*, size="1p3b"):
    if size not in {"1p3b", "14b"}:
        raise ValueError("size must be 1p3b or 14b")
    dim, ffn, heads, layers, cp, accum, base = (
        (1536, 8960, 12, 30, 4, 2, WAN_1P3B_BASE_DCP)
        if size == "1p3b" else (5120, 13824, 40, 40, 8, 4, WAN_14B_BASE_DCP)
    )
    tracker = dict(hidden_dim=768, depth=4, num_heads=12, compute_dtype="fp32",
                   context_parallel_backend="ulysses", ring_math_attention=True,
                   ring_math_query_chunk_size=8192, activation_checkpoint=True,
                   checkpoint_query_chunks=True)
    matchers = [dict(
        representor=dict(type="latent_dit", layers=(layer,), feat_dim=dim),
        tracker=deepcopy(tracker),
        params=dict(ema_beta=0.999, tracker_init_seed=42000 + index),
    ) for index, layer in enumerate((7, 11, 15))]
    model = NextGAN2VideoConfig(
        net=L(WanModel)(dim=dim, eps=1e-6, ffn_dim=ffn, freq_dim=256, in_dim=16,
                        num_heads=heads, num_layers=layers, out_dim=16, text_len=512,
                        model_type="t2v", context_parallel_backend="ulysses",
                        sac_config=SACConfig(mode="none")),
        tokenizer=L(Wan2pt1VAEInterface)(vae_pth=str(WAN_VAE_PTH), chunk_duration=81),
        conditioner=deepcopy(TextConditionerNoDropConfig), matchers=matchers,
        pretrained_dcp=str(base),
        unconditional_embedding_path=str(WAN_NEGATIVE_EMBEDDING),
        fsdp_shard_size=cp, tracker_lr=5e-5,
        latent_feature_spatial_pool=(1, 1) if size == "1p3b" else (2, 2), max_simulation_steps=4,
        lora=LoRAConfig(enabled=True, rank=256, alpha=256),
    )
    dataset = f"{WAN_250K_DATASET_ROOT}/shard-*.tar"
    cfg = imaginaire_config.Config(
        model=L(NextGAN2VideoModel)(config=model, _recursive_=False),
        optimizer=deepcopy(FusedAdamWConfig), scheduler=deepcopy(LambdaLinearSchedulerConfig),
        dataloader_train=L(create_full81_dataloader)(tar_path_pattern=dataset,
            exclude_path_patterns=(dataset.replace("shard-*.tar", "shard-0096[2-9].tar"),),
            batch_size=1, num_workers=2, shuffle_buffer=1000, prefetch_factor=2,
            shuffle_shards=True, shuffle_samples=True),
        dataloader_val=L(create_full81_dataloader)(
            tar_path_pattern=dataset.replace("shard-*.tar", "shard-00962.tar"), exclude_path_patterns=(),
            batch_size=1, num_workers=1, shuffle_buffer=1, prefetch_factor=2,
            shuffle_shards=False, shuffle_samples=False),
    )
    if cfg.model_parallel is None:
        from megatron.core import ModelParallelConfig
        cfg.model_parallel = ModelParallelConfig()
    cfg.model_parallel.context_parallel_size = cp
    cfg.job.project, cfg.job.group = "nextgan2_video_rcm", f"wan21_{size}"
    cfg.job.name = f"nextgan2-{size}-f81-layers7-11-15-pool{1 if size == '1p3b' else 2}"
    cfg.job.wandb_mode = "disabled"
    cfg.trainer.type = L(VideoTrainer)(config=PLACEHOLDER)
    cfg.trainer.distributed_parallelism = "fsdp"
    cfg.trainer.seed = 42
    cfg.trainer.grad_accum_iter, cfg.trainer.max_iter = accum, TRAINING_MAX_ITER
    cfg.trainer.logging_iter, cfg.trainer.validation_iter, cfg.trainer.max_val_iter = 10, 100, 1
    cfg.trainer.run_validation, cfg.trainer.timeout_period = False, 3600
    cfg.trainer.callbacks = LazyDict(dict(
        progress_bar=L(callback.ProgressBarCallback)(),
        iteration_logger=L(callback.IterationLoggerCallback)(),
        manual_gc=L(ManualGarbageCollection)(every_n=5),
        qualitative_sample=L(VideoSampleCallback)(every_n=100, sample_steps=(1, 2, 4),
            seed=17000, fps=16, output_subdir="nextgan2_samples", run_at_start=False, run_on_resume=False),
    ))
    cfg.checkpoint.type = L(VideoCheckpointer)()
    cfg.checkpoint.save_iter, cfg.checkpoint.load_path = 100, ""
    cfg.checkpoint.prefer_load_path = False
    cfg.checkpoint.load_training_state, cfg.checkpoint.strict_resume = True, True
    cfg.checkpoint.keys_not_to_resume = []
    cfg.optimizer.lr, cfg.optimizer.weight_decay = 1e-5, 0.01
    return cfg


def make_video_combination_config(*, combination):
    """1.3B NextGAN2 fields on clean decoded videos from frozen encoders."""
    factories = {
        "internvideo_next_dinov3": make_internvideo_next_dinov3_discriminators,
        "dinov3_vjepa2_videomaev2": make_dinov3_vjepa2_videomaev2_discriminators,
    }
    if combination not in factories:
        raise ValueError(f"Unsupported NextGAN2 combination: {combination}")
    cfg = make_config(size="1p3b")
    fields = []
    for index, spec in enumerate(factories[combination]()):
        # Share only the encoder specification. NextGAN2 retains its direct
        # FP32 vector tracker and whitening, not the GAN scalar-energy head.
        tracker = dict(cfg.model.config.matchers[0]["tracker"])
        tracker["context_parallel_backend"] = "ring"
        fields.append(dict(
            representor=spec["representor"], tracker=tracker,
            params=dict(ema_beta=0.999, tracker_init_seed=42000 + index),
        ))
    cfg.model.config.matchers = fields
    cfg.job.name = f"nextgan2-1p3b-f81-{combination}"
    return cfg
