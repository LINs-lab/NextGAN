# Wan2.1-T2V-14B · original NextGAN · B300

This preset trains on 16 GPUs from G0, starting with the converted Wan2.1-T2V-14B base weights. The first and all subsequent updates use 81 frames at 480 × 832. The target is 8,000 generator updates. Select `--preset wan14b-f81-gb16` to apply the two batch settings for this topology.

| Setting | Training value |
| --- | --- |
| Native experiment | `nextgan/wan21_14b_latent_dit`, original NextGAN loss |
| Batch per optimizer update | 16 GPUs ÷ CP8 = 2 data replicas. Each consumes microbatch 2 for 4 accumulation steps, giving **16** samples. FSDP shard size is 8. |
| Generator | Wan 14B, LoRA rank/alpha 256, AdamW at 1e-5 |
| Generator EMA | FP32 shadows of trainable LoRA parameters, initialized at G0. Decay 0.999, one update after each successful generator optimizer step. Periodic samples and VBench use these weights. |
| Discriminator | FusedAdam at 5e-5, two discriminator updates per generator update |
| Features | Three independent noisy latent-DiT fields at layers 7, 11 and 15, spatial pooling 2 × 2 |
| Data | All 970 teacher shards, cached video latents [16, 21, 60, 104], validation loop disabled |
| Checkpoints and samples | Every 100 iterations. Fixed prompt, seed 17000, 1/2/4 sampling steps, 16 fps. |

## Runtime

Use two Linux x86_64 nodes with eight B300s each, a shared filesystem, and a reachable NCCL rendezvous. The training runtime used CPython 3.10.15, PyTorch 2.14.1+cu130, torchvision 0.29.2+cu132 and Transformer Engine 2.12.0. The discriminator needs the compiled PyTorch extension for TE FusedAdam. The generic Wan `uv.lock` targets a different CUDA environment.

Install the recorded Python dependencies on both nodes. For a prepared Linux wheelhouse containing the matching PyTorch, torchvision, TE extension and dependency wheels, run from `wan/`:

```bash
python3.10 -m venv /shared/envs/wan14b
source /shared/envs/wan14b/bin/activate
python -m pip install --no-index --find-links "$WHEELHOUSE" -r recipes/wan14b_f81_gb16/requirements-b300.txt
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.get_device_capability())'
python -c 'from method.runtime import fused_adam_dtensor'
```

For an index-based installation, provision the two recorded CUDA wheels first. Point `CUDA_HOME` at a CUDA 13.0 toolkit with sm_103 support and set `CC`/`CXX` to a C++20 toolchain. With the CUDA, cuDNN and NCCL development headers available, build the PyTorch extension against that interpreter, then install the Python requirements:

```bash
python -m pip install wheel setuptools packaging ninja pybind11
NVTE_FRAMEWORK=pytorch python -m pip wheel --no-build-isolation --no-deps \
  --wheel-dir /tmp/wan14b-wheels transformer-engine-torch==2.12.0
python -m pip install --find-links /tmp/wan14b-wheels -r recipes/wan14b_f81_gb16/requirements-b300.txt
```

The original build used nvcc 13.0.88 and GCC 13.3. Make the matching CUDA runtime libraries and libstdc++ visible to the dynamic linker. The version list records the runtime used for this experiment. Binary wheels, model weights and teacher latents are external inputs.

## Input layout

Set `DATA` to an absolute directory visible at the same path on both nodes. Populate it with:

```text
pretrained/wan_base/native/Wan2.1-T2V-14B.dcp/   # native PyTorch DCP (any tensor-identical shard layout)
pretrained/wan_base/native/Wan2.1_VAE.pth
pretrained/wan_base/native/umT5_wan_negative_emb.pt
datasets/Wan_datasets/Wan2.1_14B_480p_16:9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K/
    shard-00000.tar … shard-00969.tar
pretrained/wan_base/diffusers/Wan2.1-T2V-1.3B-Diffusers/
    tokenizer/
    text_encoder/
```

Each WebDataset sample has matching `latent.pt`, `embed.pt` and `prompt.txt` members. The reference microbatch had video shape [2, 16, 21, 60, 104] and text shape [2, 512, 4096]. The fixed-prompt sampler uses the tokenizer and text encoder from the indicated Diffusers folder. Set `RCM_WAN_TEXT_ENCODER_DIR` to that folder if stored separately. The generator initializes from the **14B DCP**.

## Prepare and verify public inputs

Run the following on a machine with the Hugging Face `hf` CLI, from `wan/`. Both training nodes need access to the completed input tree. Use a directory with room for the 2,083,354,286,080-byte teacher subset, the model downloads and the converted weights.

```bash
export DATA=/shared/wan-data
recipe="$PWD/recipes/wan14b_f81_gb16"
base="$DATA/pretrained/wan_base"
teacher="$DATA/datasets/Wan_datasets"
subset='Wan2.1_14B_480p_16:9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K'
hf download worstcoder/Wan_datasets --repo-type dataset \
  --revision 56c9de72f8bf6fa5b825aa88a1bf3650354dd6fc \
  --include "$subset/shard-*.tar" --local-dir "$teacher"
(cd "$teacher/$subset" && sha256sum --check "$recipe/teacher-shards.sha256")

hf download Wan-AI/Wan2.1-T2V-14B-Diffusers \
  --revision 38ec498cb3208fb688890f8cc7e94ede2cbd7f68 --include 'transformer/*' \
  --local-dir "$base/diffusers/Wan2.1-T2V-14B-Diffusers"
hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --revision 0fad780a534b6463e45facd96134c9f345acfa5b --include 'text_encoder/*' 'tokenizer/*' \
  --local-dir "$base/diffusers/Wan2.1-T2V-1.3B-Diffusers"
hf download worstcoder/Wan Wan2.1_VAE.pth umT5_wan_negative_emb.pt \
  --revision 18554de6b48df8ab2ae274972a076b27ad5cb602 --local-dir "$base/native"
(cd "$base" && sha256sum --check "$recipe/model-inputs.sha256")
python scripts/convert_diffusers_wan.py --diffusers "$base/diffusers/Wan2.1-T2V-14B-Diffusers" \
  --out-dir "$base/native" --model-name Wan2.1-T2V-14B --transformer-only --to-dcp
```

The converter writes both a native `.pth` and the training DCP (about 57 GB each). The 12 public transformer shard hashes match the original training DCP when its 1,095 tensors are serialized with the public headers and layout. For both the original and independently converted layouts, the preset reads the base DCP once per preflight and verifies tensor names, shapes, dtypes and values. Allow for a sequential pass over roughly 57 GB of weights. The [teacher manifest](teacher-shards.sha256) covers every shard in the pinned [480p dataset](https://huggingface.co/datasets/worstcoder/Wan_datasets/tree/56c9de72f8bf6fa5b825aa88a1bf3650354dd6fc). Run its full checksum check once when preparing the inputs. Training startup checks shard names, count and nonempty files.

## Train from G0

Run from `wan/`. Set `NODE_RANK` to 0 and 1 on the respective hosts. Use the same master address, port and new shared output directory on both. One process per node invokes the entry, which starts eight GPU workers via torchrun.

```bash
export DATA=/shared/wan-data
export OUT=/shared/runs/wan14b-g0
export MASTER_ADDR=node0 MASTER_PORT=29500
export NODE_RANK=0  # set to 1 on the second node
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
args=(--preset wan14b-f81-gb16 --nnodes 2 --nproc-per-node 8
      --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT"
      --data-root "$DATA" --output-root "$OUT")
python reproduce.py plan "${args[@]}"
python reproduce.py check --cpu-only "${args[@]}"
python reproduce.py train "${args[@]}"
```

The CPU check compares the native resolved configuration to the released EMA configuration and checks assets. Its fresh run report must have `selected_checkpoint: null`, `global_batch: 16`, `grad_accum: 4`, `cp: 8` and `fsdp: 8`. The training command repeats admission and checks the B300 runtime and optimizer backend. A previous run's automatically discovered checkpoint causes the fresh preset to stop before launching workers.

## Outputs and explicit continuation

Within `OUT/nextgan/wan21_14b_latent_dit/gan_video_rcm/wan21_14b/nextgan-14b-f81-layers7-11-15-pool2/`, the trainer writes `config.yaml`, `checkpoints/iter_*/` and `gan_samples/`. Each periodic demo includes a video and metadata for the fixed prompt and sampling steps.

To resume, set `CHECKPOINT` to a complete `checkpoints/iter_*` directory from this recipe and set a new output root in the `args` array. Run on the same two-node topology.

```bash
python reproduce.py check --cpu-only "${args[@]}" --resume "$CHECKPOINT"
python reproduce.py train "${args[@]}" --resume "$CHECKPOINT"
```

The native restore loads generator and discriminator weights, EMA shadows and update count, both optimizer states, both schedulers and trainer iteration. The checkpoint format omits the full RNG state and WebDataset cursor, so restarting can change the subsequent sample stream. Resuming requires a checkpoint created with EMA enabled from G0. Keep `config.yaml` beside the parent run's `checkpoints/` directory when moving a reproduced run.

## Source and verification

[recipe.json](recipe.json) specifies the release settings. [reference-config.json](reference-config.json) pins the full native training configuration, including generator EMA. It normalizes the data-root prefix and process-local function addresses. The check uses the same native serializer as the trainer, including its string representation of scalar fields. The [provenance record](provenance.json) includes source and checkpoint metadata digests.

The shared Wan backbone includes the one-line change used in the real run so feature extraction enters PyTorch module hooks under FSDP. The experiment entry and patched backbone match the submitted SHA256 values. The remaining training logic uses the existing Wan source in this checkout. From `wan/`, run `python -m pytest -q tests/test_wan14b_b300_preset.py` with pytest installed to exercise launch selection, fresh-start admission and feature-extraction hooks. Source attribution is in [third-party notices](../../third_party/UPSTREAM.md).
