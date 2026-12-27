# Wan2.1 video methods

NextGAN, NextGAN2, Logistic GAN and TBSM training and sampling with Wan2.1.
Native rCM is retained as an independent comparison method. The project builds
on adapted rCM / Imaginaire infrastructure; see [source attribution](third_party/UPSTREAM.md)
and [repository notices](../THIRD_PARTY_NOTICES.md).

Start with the [reproduction entry](REPRODUCE.md) and the
[configuration index](method/configs/README.md). There are **21 public
representation experiments**, plus the independent native rCM registry.
Every public representation experiment uses **81 frames at 480×832**.

The original NextGAN recipes for Wan 1.3B and 14B track the generator's trainable weights in FP32 with EMA decay 0.999 from G0. The current training recipes use EMA for sampling and VBench. The original published 14B evaluation used the live generator. The [14B B300 recipe](recipes/wan14b_f81_gb16/README.md) uses 81 frames from the first update and global batch 16.

## Quick start

Use Python 3.10–3.12 and `uv` in a separate Linux/CUDA environment for this
directory. The ImageNet project has different dependencies. Supply the model and dataset assets below
before starting training.

```bash
cd wan
python3 reproduce.py setup
uv run --no-sync python reproduce.py list
uv run --no-sync python reproduce.py --help
```

`reproduce.py` selects one or several experiments, checks inputs and resource
layouts, launches training, and samples a selected checkpoint. Its plan mode
prints commands without launching training. See [REPRODUCE.md](REPRODUCE.md) for
single-node, multi-node, full-resume and sampling examples.

## Code structure

```text
wan/
├── reproduce.py                 # Experiment selection and execution
├── method/
│   ├── models/                  # WanBase and independent method implementations
│   ├── objectives/              # Losses, displacement targets and trackers
│   ├── backbones/               # Wan2.1 DiT, VAE, LoRA and JVP support
│   ├── representations/         # Latent-DiT and frozen video encoders
│   ├── configs/
│   │   ├── builders/            # Shared construction; not experiment aliases
│   │   └── experiments/         # nextgan, nextgan2, logistic, tbsm, rcm
│   ├── data/
│   ├── training/
│   ├── checkpointing/
│   ├── sampling/
│   └── runtime/
├── scripts/                     # Training, checkpoint, asset and VBench tools
├── third_party/imaginaire/      # Adapted shared infrastructure
├── evaluation/
└── tests/
```

```text
NextGAN / Logistic GAN ─┐
NextGAN2 ───────────────┼── WanRepresentationModel ── WanBase
TBSM ──────────────────┘                              ↑
rCM / causal rCM ─────────────────────────────────────┘
```

`WanBase` handles precision, common network construction and context-parallel
synchronization. `WanRepresentationModel` adds shared LoRA, decoder, feature
extraction and rollout support. Each method owns its training objective,
tracker or teacher, optimizer schedule and checkpoint components. NextGAN2
does not inherit TBSM. rCM owns its consistency/DMD/JVP objectives, fake-score
model, EMA and sampling conventions.

Python imports use `method.*` and `third_party.imaginaire.*`. The source
folder `wan2.1` is a working directory, not a dotted Python package.
Old package names, recipe aliases and pickles referencing them are unsupported.
To load existing weights, construct the matching current recipe. Model state
keys, optimizer roles, job identities and external asset environment variables
retain their existing names; the directory rename does not migrate retired
scientific settings.

## Retained methods

| Method | Training objective and representations |
| --- | --- |
| NextGAN | Gradient Matching: fits scalar-energy gradients to feature displacement |
| NextGAN2 | Direct-vector tracking in feature space, EMA whitening, token normalization and displacement magnitude |
| Logistic GAN | Logistic adversarial training with the retained representation configurations |
| TBSM | Standard TBSM attraction, repulsion and tracking; VideoMAE, latent-DiT or encoder combinations |
| rCM | Native consistency/distillation methods with their own experiment registry |

Each representation method has latent-DiT at both 1.3B and 14B, and both
**InternVideoNext + DINOv3** and **DINOv3 + V-JEPA2 + VideoMAE v2** at 1.3B.
The index also lists the retained 14B encoder combinations and TBSM VideoMAE
experiments. It distinguishes the 21 public experiments from six shared builders.

External encoders receive **clean decoded video**, without feature noise.
Latent-DiT receives `z_t = (1-t/1000)*z + (t/1000)*epsilon` and the matching `t`.
Real and generated endpoints share time and FP32 Gaussian noise, with uniform
time over 0..1000. All four latent-DiT methods extract three independent fields
at blocks7/11/15 in one Wan pass, with one tracker per field. The 1.3B
recipes use no spatial pooling; the 14B recipes use spatial pool2×2. There is no auxiliary velocity head.

NextGAN2 retains per-field whitening statistics, token normalization, raw
feature displacement, tracker/generator batch replay and generator EMA.
All public recipes train for 8,000 outer iterations. Scientific settings, data
splits, precision and effective batch still differ; these are not matched-compute comparisons.

## Dependencies

Torch 2.6.0 and Torchvision 0.21.0 are pinned. `uv.lock` records the resolved
Python dependencies; use `--locked` to detect a stale dependency definition.

```bash
uv sync --locked                         # Core training and native sampling
uv sync --locked --extra representors    # InternVideo-Next local model code
uv sync --locked --extra baseline        # Diffusers-backed comparisons
```

Transformers supports prompt encoding and the external encoders. Text-model
imports are delayed until prompt encoding. Cached-text training uses dataset
embeddings; fixed-prompt callbacks still need a local tokenizer/text encoder.
The default NextGAN2 callback reuses cached embeddings.

VBench is optional. Prepare the pinned evaluator with `python scripts/prepare_vbench.py` before offline scoring. VBench has a separate [dependency list](evaluation/vbench_requirements_shared.txt).
VisionReward needs its own environment; see the
[evaluation guide](evaluation/vbench_text2video/README.md). The optional AnyFlow
baseline additionally needs its external `far` source on `PYTHONPATH`.

CUDA attention kernels and Transformer Engine must match the target environment.
Preserve the FusedAdam backend used by the checkpoint being resumed. CPU tests
do not validate those extensions, full-model memory use or GPU throughput.

## Assets and paths

Set `RCM_DATA_ROOT` before importing any recipe. The shared base layout is:

```text
RCM_DATA_ROOT/
├── pretrained/wan_base/
│   ├── native/
│   │   ├── Wan2.1-T2V-1.3B.dcp/.metadata
│   │   ├── Wan2.1-T2V-14B.dcp/.metadata
│   │   ├── Wan2.1_VAE.pth
│   │   └── umT5_wan_negative_emb.pt
│   └── diffusers/Wan2.1-T2V-1.3B-Diffusers/
│       ├── tokenizer/
│       └── text_encoder/
└── datasets/Wan_datasets/
    └── Wan2.1_14B_480p_16:9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K/
        └── shard-*.tar
```

Supply the selected base model and representors at the paths in its recipe.
DCP directories need all referenced shards, not just `.metadata`. Text sampling
needs the tokenizer and text encoder shown above. Training/resume requires the
base assets and encoders even when a complete training checkpoint is supplied.
NextGAN2 inference also constructs every representation field and restores its
normalization statistics. TBSM inference normally removes training-only matchers.
Native rCM retains its separate `assets/` convention and explicit path overrides.

| Setting | Purpose / default |
| --- | --- |
| `RCM_DATA_ROOT` | Shared assets; defaults to this directory's `data/` |
| `IMAGINAIRE_OUTPUT_ROOT` | Training output root; existing project/group/job names are preserved |
| `RCM_WAN_TEXT_ENCODER_DIR` | Fixed-prompt callback text assets; defaults to the shared 1.3B Diffusers directory |
| sampler `--text-model` | Text assets for standalone sampling |
| `WAN_ASSET_ROOT` | Preparation destination; defaults to data-root `pretrained/wan_base/` |
| `RCM_WAN_OUTPUT_DIR` | Native rCM download destination; defaults to data-root `pretrained/rcm_trained/worstcoder-rcm-Wan/` |
| `VBENCH_CACHE_DIR` | Evaluation assets; defaults to local `runs/vbench/vbench_cache/` |

[scripts/prepare_wan_assets.sh](scripts/prepare_wan_assets.sh) and
[scripts/convert_diffusers_wan.py](scripts/convert_diffusers_wan.py) prepare the
base Wan assets. These paths do not move or download existing assets by
changing an environment variable. Preserve input versions and manifests.

Each dataset tar sample contains `latent.pt`, `embed.pt` and `prompt.txt`.
Cached latents must have shape `[16,21,60,104]`; the loader rejects cropping or
resizing. NextGAN2 training excludes shards00962..00969 and validates on
shard00962. Other methods retain their configured splits; the streaming
configuration uses all shards with validation disabled.

The default NextGAN2 layout uses 32 GPUs with global batch16 per T/G phase:

| Model | Context parallel | FSDP shard | Accumulation |
| --- | ---: | ---: | ---: |
| 1.3B | 4 | 4 | 2 |
| 14B | 8 | 8 | 4 |

`global_batch = total_GPUs / CP × microbatch × accumulation`.
The launcher checks the selected topology; it does not adjust it silently.
Ulysses requires Wan's head count to be divisible by CP. Changing DP or
accumulation may change feature-EMA statistics and the numerical trajectory.

## Checkpoints and sampling

Latent-DiT recipes now use three fields at blocks7/11/15 and size-specific
pooling (1.3B: 1×1; 14B: 2×2). Their new job names prevent automatic resume
from earlier latent configurations. Start these experiments in fresh output
directories; older single-field or different-pooling training checkpoints do
not reproduce the new recipe. Restore only checkpoints from the matching
three-field configuration.


Initialization DCP, complete training checkpoints and inference-only loads are
separate operations. Full resume restores model/EMA, optimizers, schedulers,
scaler and iteration. Native checkpoints do **not** save the complete RNG/data
cursor, so resuming is not bitwise identical to uninterrupted training.

A job normally resumes its `latest_checkpoint.txt`. An explicit resume must set
`checkpoint.load_path`, `prefer_load_path=True`, `load_training_state=True`,
`strict_resume=True` and `keys_not_to_resume=[]`. The unified entry supplies
these settings for `--resume`. Select the exact matching recipe.

Standalone sampling selects a complete model checkpoint without loading
training optimizers. NextGAN2 loads its EMA and all representation statistics;
missing required state or mismatched tensor shapes fail strict loading.
The three entries `sample_checkpoint`, `sample_gan_checkpoint` and
`generate_vbench` share inference configuration preparation. Full81 is required.

For direct sampling without the unified entry:

```bash
uv run --no-sync python -m torch.distributed.run --standalone --nproc_per_node=4 --module \
  scripts.sample_checkpoint \
  --config-module method.configs.experiments.nextgan2.wan21_1p3b \
  --checkpoint /path/to/checkpoints/iter_000008000 --output-dir /path/to/samples \
  --context-parallel-size 4 --fsdp-shard-size 4 --seed 17000
```

Use `scripts.generate_vbench` with the same recipe and checkpoint for benchmark
video generation. Each output directory has a manifest binding the checkpoint,
recipe, prompts, time grid, seed, NFE and worker groups. Changed protocols need
new output directories. Group completion receipts certify expected files, not
video decoding or final scores. Follow the [evaluation guide](evaluation/vbench_text2video/README.md)
for scoring and complete decoding checks.

The recorded 1.3B G8000 EMA result used **NFE2, sigma_max1600, CFG1**, with VBench
82.77 total. Those inference settings differ from the native sigma80 default;
pass `--steps 2 --sigma-max 1600` to the VBench generator to select them.

## Native rCM

[registry_distill.py](method/configs/experiments/rcm/registry_distill.py) registers
native bidirectional and causal experiments. Choose one explicitly:

```bash
uv run --no-sync python -m scripts.train \
  --config method/configs/experiments/rcm/registry_distill.py --dryrun \
  -- experiment=wan2pt1_1pt3B_res480p_t2v_rCM
```

Its model, asset conventions and sampling callbacks remain method-specific.
Strict restoration rejects incompatible model roles and EMA/fake-score state;
metadata and validation failures propagate collectively across ranks. The
comparison tool `scripts.generate_baseline_vbench --method rcm` is also retained.

## Verification

The test suite covers configurations, training updates on small CPU models,
strict DCP restoration, sampling preparation and distributed error handling.
For the separate CUDA regression, use `torchrun --standalone --nproc-per-node=2 tests/run_fused_adam_regression.py` with Transformer Engine installed. The optional VBench integration tests require the prepared evaluator.

```bash
python -m pytest -q tests
```

Install pytest in the testing environment separately. To validate a training run, sample its EMA checkpoint and verify decoding and VBench coverage using the evaluation guide above.
