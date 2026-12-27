# Configuration index

Choose one of the **21 public experiments** below for training or checkpoint
sampling. Names describe the method, Wan model size and representation. Node
counts, GPU counts, learning rates and batch sizes are configuration fields,
not module-name suffixes. Every experiment uses 81 frames at 480×832.

Use a file path with `--config`, and the corresponding dotted module name with
`--config-module`. For example,
`experiments/nextgan2/wan21_1p3b.py` corresponds to
`method.configs.experiments.nextgan2.wan21_1p3b`.

## Public experiments

| Method | Representation / variant | 1.3B | 14B |
| --- | --- | --- | --- |
| NextGAN2 | Latent-DiT blocks7/11/15; shared time/noise, whitening and token normalization | [Configuration](experiments/nextgan2/wan21_1p3b.py) | [Configuration](experiments/nextgan2/wan21_14b.py) |
| NextGAN2 | InternVideoNext + DINOv3; clean video features | [Configuration](experiments/nextgan2/wan21_1p3b_internvideo_next_dinov3.py) | — |
| NextGAN2 | DINOv3 + V-JEPA2 + VideoMAE v2; clean video features | [Configuration](experiments/nextgan2/wan21_1p3b_dinov3_vjepa2_videomaev2.py) | — |
| NextGAN | Latent-DiT blocks7/11/15, size-specific pooling | [Configuration](experiments/nextgan/wan21_1p3b_latent_dit.py) | [Configuration](experiments/nextgan/wan21_14b_latent_dit.py) |
| NextGAN | DINOv3 + V-JEPA2 + VideoMAE v2 | [Configuration](experiments/nextgan/wan21_1p3b_dinov3_vjepa2_videomaev2.py) | [Configuration](experiments/nextgan/wan21_14b_dinov3_vjepa2_videomaev2.py) |
| NextGAN | InternVideoNext + DINOv3 | [Configuration](experiments/nextgan/wan21_1p3b_internvideo_next_dinov3.py) | — |
| Logistic GAN | Latent-DiT blocks7/11/15, paired shared time/noise | [Configuration](experiments/logistic/wan21_1p3b_latent_dit.py) | [Configuration](experiments/logistic/wan21_14b_latent_dit.py) |
| Logistic GAN | InternVideoNext + DINOv3 | [Configuration](experiments/logistic/wan21_1p3b_internvideo_next_dinov3.py) | [Configuration](experiments/logistic/wan21_14b_internvideo_next_dinov3.py) |
| Logistic GAN | DINOv3 + V-JEPA2 + VideoMAE v2 | [Configuration](experiments/logistic/wan21_1p3b_dinov3_vjepa2_videomaev2.py) | [Configuration](experiments/logistic/wan21_14b_dinov3_vjepa2_videomaev2.py) |
| TBSM | VideoMAE | [Configuration](experiments/tbsm/wan21_1p3b_videomae.py) | [Configuration](experiments/tbsm/wan21_14b_videomae.py) |
| TBSM | Three latent-DiT fields at blocks7/11/15, size-specific pooling | [Configuration](experiments/tbsm/wan21_1p3b_latent_dit.py) | [Configuration](experiments/tbsm/wan21_14b_latent_dit.py) |
| TBSM | InternVideoNext + DINOv3 | [Configuration](experiments/tbsm/wan21_1p3b_internvideo_next_dinov3.py) | — |
| TBSM | DINOv3 + V-JEPA2 + VideoMAE v2 | [Configuration](experiments/tbsm/wan21_1p3b_dinov3_vjepa2_videomaev2.py) | — |

Each representation method has latent-DiT at both Wan sizes and both encoder
combinations at 1.3B. Previously retained 14B encoder experiments remain listed;
new combination entries in this round are 1.3B only. Logistic GAN exposes
latent-DiT and the two encoder combinations. Its standalone external-encoder
experiments have been removed without aliases. Its three-encoder combination
uses the same fresh representation specifications as NextGAN 1.3B.

NextGAN, NextGAN2, Logistic GAN and TBSM all provide latent-DiT
entries at both sizes. All four methods use independent block7/11/15 fields,
without spatial pooling at 1.3B and with pool2×2 at 14B. Native rCM retains its own consistency objective
and does not use the representation/tracker schema.

Combination recipes preserve their configured field order. Each encoder has
its own tracker. All external encoders receive clean video decoded from clean
latents: no feature timestep or feature noise is sampled. NextGAN2 keeps its
whitening statistics, token normalization, displacement magnitude, shared-batch
T/G replay and generator EMA on these external routes; its trackers remain FP32.
All latent-DiT routes query the frozen Wan denoiser using noisy latents and
matching times, fixed to shared uniform time0..1000 and shift1 with the same
Gaussian noise at both endpoints. Noise-range and shift selectors are removed.
Each latent field selects exactly one block. All three fields share one Wan
feature pass, with an independent tracker per field.

All 21 public experiments use `trainer.max_iter=8000`, shared by their builders.
This is the trainer's outer-iteration limit; optimizer update schedules and
effective batch sizes still differ by method. Native rCM budgets are unchanged.

These remain distinct scientific settings, not matched-compute comparisons.
Tracker precision, spatial pooling, learning rates, effective batch and data split
remain specific to each configuration. Inspect the
effective values before comparing or changing resource layouts. New 14B
NextGAN/TBSM variants, Logistic latent-DiT 14B and the new encoder combinations
have CPU configuration and small-model runtime validation only; GPU memory, throughput and full training runs
have not been validated. A 14B variant selects the 40-layer, 5120-channel Wan
backbone and its own pretrained checkpoint; latent feature widths follow it.

## Shared builders

The following **six complete callable builders** expose `make_config()` for
composition and customization. They can construct runnable configurations when
provided with the required assets and compatible resources, but they are **not
the recommended experiment entries**. Prefer the named experiments above.

| Builder | Construction role |
| --- | --- |
| [builders.nextgan2](builders/nextgan2.py) | Independent NextGAN2 latent configuration; `make_video_combination_config(...)` supplies clean video ensembles at 1.3B |
| [builders.nextgan_video](builders/nextgan_video.py) | NextGAN with decoder-backed VideoMAE features |
| [builders.nextgan_latent](builders/nextgan_latent.py) | NextGAN with three latent-DiT fields and size-specific spatial pooling |
| [builders.logistic](builders/logistic.py) | Logistic GAN components; `make_latent_config(size=...)` supplies the three-field experiments |
| [builders.logistic_streaming](builders/logistic_streaming.py) | F81 Logistic decoder-streaming setup used by external-encoder experiments |
| [builders.tbsm](builders/tbsm.py) | TBSM components and its default VideoMAE matcher |

[builders.common](builders/common.py) supplies fresh Wan, VAE, conditioner and
LoRA specifications, data loaders, optimizer/scheduler copies and callbacks. It
selects no method model or objective. [builders.adversarial](builders/adversarial.py)
constructs `GANVideoConfig` and the common NextGAN/Logistic discriminator schema.
NextGAN calls it directly and does not construct a Logistic or TBSM recipe first.
The Logistic builder fixes the Logistic objective; objective selection belongs
to the common adversarial builder used by each method.
NextGAN2 retains its own independent builder, model and feature-space objective.
[builders.representors](builders/representors.py) constructs the two shared
encoder combinations; [builders.logistic_combinations](builders/logistic_combinations.py)
assembles Logistic settings for each Wan size. Builders do not import experiment modules. The common runtime uses
`VideoTrainer`, `VideoCheckpointer`, `VideoSampleCallback` and
`EarlyVideoSampleCallback`. Model lifecycle support lives in
`WanRepresentationModel`; `GANVideoModel` and `GANVideoConfig` retain the actual
shared NextGAN/Logistic implementation and schema.
The generic callback's default output folder is `video_samples`. Every retained
recipe explicitly preserves its `gan_samples`, `tbsm_samples` or
`nextgan2_samples` folder.

## Commands and run identity

Run commands from `wan/`. Set `RCM_DATA_ROOT` before importing a config.
The main [training and checkpoint guide](../../README.md) describes assets,
parallel layouts, full resume and inference-only loading.

```bash
export RCM_DATA_ROOT=/path/to/video-assets
export IMAGINAIRE_OUTPUT_ROOT=/path/to/unique-output
export NPROC_PER_NODE=8
python -m scripts.preflight \
  --config method/configs/experiments/nextgan2/wan21_1p3b.py --gpus 32
bash scripts/train.sh \
  method/configs/experiments/nextgan2/wan21_1p3b.py
```

The 32-GPU example assumes four pods with eight GPUs each. The platform must
supply `WORLD_SIZE=4`, each pod's `RANK`, and the rendezvous address/port; outside
that launcher, set a matching torchrun topology explicitly.

For checkpoint sampling, select the experiment that produced the checkpoint:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 --module \
  scripts.sample_checkpoint \
  --config-module method.configs.experiments.nextgan2.wan21_1p3b \
  --checkpoint /path/to/checkpoints/iter_000008000 \
  --output-dir /path/to/samples --context-parallel-size 4 --fsdp-shard-size 4
```

Former configuration modules, runtime package aliases, script wrappers and
class aliases have been **deleted without compatibility aliases**. Training
commands, `--config-module` arguments and Python imports must use the current
paths. Old pickles that reference removed names are not supported; direct
loading of historical `config.pkl` files is not guaranteed.
Model and representation fields are validated against current schemas before
training or sampling starts. Forced overrides with unknown or removed keys are
rejected, including default-valued old switches in otherwise loadable pickles.

The package rename preserves training parameters, `job.name`, resulting job/output
paths and checkpoint behavior. Existing run names can contain historical labels
such as `acc4` or `t0-500`; read the current configuration for accumulation and
the fixed feature-input policy above. Existing weights can be loaded with a matching current
configuration; model state keys and optimizer roles have not been renamed.
This does not migrate retired scientific options or make old generation
manifests interchangeable. Use a new output directory when a manifest requires
a deleted recipe or script name. VBench uses the sampler label
`wan_backward_simulation`; old labels are not treated as the same task.

## Independent native rCM registry

The native rCM experiment matrix remains under
[experiments/rcm](experiments/rcm/) with its separate
[registry_distill.py](experiments/rcm/registry_distill.py). Its bidirectional and
causal recipes are retained. They are outside the 21 public representation
experiments and six builders indexed above. See the
[native rCM section](../../README.md#native-rcm) for invocation
and its asset conventions.

The current three-field latent-DiT experiments use new job names. Use fresh
output directories and checkpoints from the matching layer/pooling configuration;
older single-field or different-pooling runs are not equivalent.
The three-field latent recipes require fresh GPU memory and throughput validation;
CPU configuration, gradient and checkpoint tests do not establish GPU capacity.

Training and sampling entry points validate the three latent fields and
size-specific pooling for all four methods, including trusted `config.pkl`
inputs. Old single-field, reordered-layer or wrong-pooling configurations are
rejected before GPU initialization; they are not silently migrated.
