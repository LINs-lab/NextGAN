# Unified reproduction entry

`reproduce.py` selects the current 21 public recipes without importing model code
for listing or planning. It wraps the existing training, preflight and checkpoint
sampler. It does not download model assets, submit cluster jobs, change recipe
CP/FSDP/accumulation/learning rates, or run several experiments concurrently.

For two-node B300 training from G0 with generator EMA, use the [Wan 14B F81 global-batch-16 preset](recipes/wan14b_f81_gb16/README.md) and its CUDA-specific dependencies.

## Prepare the environment

From `wan/`:

```bash
uv sync --locked --extra representors
uv run --no-sync python reproduce.py list
```

The equivalent dependency-only entry is `python reproduce.py setup`; add
`--baseline` for Diffusers baseline dependencies, or `--dry-run` to print its
locked `uv sync` command. Setup installs Python packages, not model assets.
Recipes requesting `fusedadam` additionally need a compatible Transformer Engine
installation for the GPU environment. NextGAN and Logistic GAN also select
FusedAdam for their discriminator independently of the generator optimizer,
including the 14B recipes whose generator uses AdamW. Actual training refuses
these implicit AdamW fallbacks. `--set optimizer.optim_type=adamw` changes only
the generator; it does not remove the GAN discriminator's backend requirement.

For **any working directory**, use the project environment explicitly:

```bash
WAN_ROOT=/absolute/path/to/NextGAN/wan
uv run --project "$WAN_ROOT" --no-sync python "$WAN_ROOT/reproduce.py" list
```

The commands below assume `wan/` is the current directory. Elsewhere use the
same `uv run --project "$WAN_ROOT" --no-sync python "$WAN_ROOT/reproduce.py"`
prefix. A bare system Python after `uv sync` does not select the installed venv.

## Choose and inspect

```bash
uv run --no-sync python reproduce.py list
uv run --no-sync python reproduce.py list --native
uv run --no-sync python reproduce.py plan \
  --experiment nextgan2/wan21_1p3b --nproc-per-node 8 --nnodes 4 \
  --node-rank 0 --master-addr node0 \
  --data-root /absolute/path/to/assets --output-root /absolute/path/to/results
```

Use a listed ID, its list number, canonical dotted module, or repository-relative
config path. Repeat `--experiment`, or provide several IDs after it. `--all`
selects exactly the 21 public recipes and excludes the native rCM registry.
`list --native` discovers registered rCM names using the installed runtime but
loads no weights. `plan` and `train/sample --dry-run` print executable shell
commands without importing the runtime, checking assets, or launching torchrun.
Commands include the effective asset/output roots and normalized `PYTHONPATH`,
so inherited relative import paths keep their meaning after changing directory.
Paths containing spaces are supported. The NextGAN2 training examples use four
nodes with eight GPUs each (world size 32, default global batch 16). For an actual
run, execute the same selection on every node with its corresponding
`--node-rank` (0, 1, 2 or 3) and the same `--master-addr`.

GPU topology is explicit: provide `--nproc-per-node` (or `NPROC_PER_NODE`) and
`--nnodes` (default 1). The entry never adjusts accumulation to compensate for a
world-size change. Choose the world size required by the experiment; a different
DP size changes effective batch. `check` reports the effective CP, FSDP,
accumulation and global batch without modifying them.

```bash
uv run --no-sync python reproduce.py check \
  --experiment nextgan2/wan21_1p3b --nproc-per-node 8 --nnodes 4 \
  --node-rank 0 --master-addr node0 \
  --data-root /absolute/path/to/assets --output-root /absolute/path/to/results
```

Checks cover the existing configuration policy, nonempty local asset paths,
DCP metadata readability, all referenced payload files and byte extents, required
checkpoint components, configured training and
validation shard presence, fixed-prompt callback text assets, output parent
writability, requested fused optimizer availability and local CUDA device count.
They do not hash weights, deserialize every tensor, inspect all tar samples, certify GPU memory capacity,
or verify remote nodes. `check --cpu-only` checks configuration/assets without
certifying CUDA or the fused optimizer backend. Missing prerequisites fail
before starting any selected training process.

Public recipe asset lookup uses `--data-root`, then `RCM_DATA_ROOT`, then
`wan/data/`. Native rCM preserves its recipe-relative asset paths; override
those explicitly with `--set` as shown below.
Callback fixed prompts retain their separate `RCM_WAN_TEXT_ENCODER_DIR` override.
Dataset identities, exclude patterns and validation splits come from each recipe.
Provide the assets listed in the main README; this entry does not create them.

## Train one, several, or all

```bash
uv run --no-sync python reproduce.py train \
  --experiment nextgan2/wan21_1p3b --nproc-per-node 8 --nnodes 4 \
  --node-rank 0 --master-addr node0 \
  --data-root /absolute/path/to/assets --output-root /absolute/path/to/results

uv run --no-sync python reproduce.py train \
  --experiment nextgan/wan21_1p3b_latent_dit logistic/wan21_1p3b_latent_dit \
  --nproc-per-node 8 --nnodes 4 --node-rank 0 --master-addr node0 \
  --data-root /absolute/path/to/assets --output-root /absolute/path/to/results

uv run --no-sync python reproduce.py train --all --nproc-per-node 8 --nnodes 4 \
  --node-rank 0 --master-addr node0 \
  --data-root /absolute/path/to/assets --output-root /absolute/path/to/results --dry-run
```

Run the same selection on all four nodes with ranks 0 through 3. Every recipe
also requires its documented topology; the entry reports the resulting global
batch and does not compensate for a topology change.

A real multi-selection first checks every selected experiment, then runs them
sequentially and stops on the first failure. Install and provision assets for
all selected routes before executing `--all`.

Each choice receives an isolated output subroot:
`OUTPUT_ROOT/EXPERIMENT_ID/PROJECT/GROUP/JOB_NAME/`. Recipe job names and identities
remain unchanged. The entry prints the effective job and checkpoint directories
when checks succeed. This prevents similarly named runs or user job overrides
from sharing a latest-checkpoint pointer. Selecting the same ID and output root
again retains the underlying runtime's automatic latest-resume behavior.

Explicit configuration changes use repeatable `--set key=value`; these are passed
to the existing Hydra override mechanism and shown in the command. They are user
changes to the experiment. Checkpoint restoration keys and whole-checkpoint
dictionary overrides are reserved for `--resume`. Training restoration always
requires all four state categories; model-only loading belongs to sampling.

## Complete checkpoint restoration

```bash
uv run --no-sync python reproduce.py train \
  --experiment nextgan2/wan21_1p3b --nproc-per-node 8 --nnodes 4 \
  --node-rank 0 --master-addr node0 \
  --data-root /absolute/path/to/assets --output-root /absolute/path/to/results \
  --resume /absolute/path/to/checkpoints/iter_000008000
```

Run the resume command on all four nodes with their respective ranks.
`--resume` requires exactly one selection. It prefers the explicit checkpoint,
loads model/optimizer/scheduler/trainer state strictly with size matching, and
clears restoration exclusions. Required optimizer roles follow the selected
method and checkpoint implementation. The check also examines automatic latest
restoration, so incomplete local checkpoints do not silently pass readiness.
The native checkpointer retains its existing RNG/data-cursor behavior; this
wrapper adds no RNG or dataset state to its checkpoint format.

## Multiple nodes

Run the same selection on every node, with its actual rank and shared roots:

```bash
uv run --no-sync python reproduce.py train \
  --experiment nextgan2/wan21_1p3b --nproc-per-node 8 --nnodes 4 \
  --node-rank 0 --master-addr node0 --master-port 29500 \
  --data-root /shared/assets --output-root /shared/results
```

Use ranks 0, 1, 2 and 3 on the four nodes. World size is 32 in this example.
Resources and assets must exist on each participating node; the entry neither
allocates them nor changes priority/quota. Multi-node multi-selection additionally
requires identical selection order on every node.

## Sample a public representation checkpoint

```bash
uv run --no-sync python reproduce.py sample \
  --experiment nextgan2/wan21_1p3b --nproc-per-node 4 \
  --sample-cp 4 --sample-fsdp 4 --data-root /absolute/path/to/assets \
  --checkpoint /absolute/path/to/checkpoints/iter_000008000 \
  --sample-output /absolute/path/to/videos --steps 1 2 4 \
  --prompt 'A golden retriever runs across a grassy field.'
```

Sampling accepts one recipe, uses `scripts.sample_checkpoint`, retains 81 frames,
and forces strict model-only loading. Select the configuration that produced the
weights. Optional controls are `--text-model`, `--unconditional-embedding`,
`--guidance-scale`, `--seed`, and `--fps`. Sampling CP/FSDP are explicit and passed
to the existing preparation helper. Training-only `--set` is not accepted here.

## Native rCM

```bash
uv run --no-sync python reproduce.py list --native
uv run --no-sync python reproduce.py plan \
  --rcm-experiment wan2pt1_1pt3B_res480p_t2v_rCM --nproc-per-node 8 \
  --set model.config.teacher_ckpt=/absolute/path/to/Wan2.1-T2V-1.3B.dcp \
  --set model.config.tokenizer.vae_pth=/absolute/path/to/Wan2.1_VAE.pth \
  --set dataloader_train.tar_path_pattern='/absolute/path/to/data/shard-*.tar'
```

This passes the registry and `experiment=...` to the unchanged native training
route. Supply every selected native recipe's own required assets, dataset and
resource topology; placeholders and dummy training loaders fail checks. Native
recipes can require prior teacher/student stages. Their callbacks remain the
native sampling route: `sample` intentionally refuses native rCM rather than
passing its configuration to the representation sampler.

Native fixed-prompt callbacks additionally require their configured UMT5 weight
file and the local `google/umt5-xxl` tokenizer cache. The entry checks that cache
without downloading or constructing the text encoder. When every native
fixed-prompt callback is disabled, these unused text assets are not required.
