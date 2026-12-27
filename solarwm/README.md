# SolarWM-H3-33B with NextGAN2

Camera-conditioned autoregressive video generation from a first frame, prompt and camera trajectory. This recipe adds a Stage 2 NextGAN2 objective to the native SolarWM MiniMax-H3 backend. For joint video and audio generation, see the [H3 guide](../h3/README.md).

| Recipe | Weights and execution |
| --- | --- |
| [Train from G0](configs/train-optimized.yaml) | Optimized execution from the first update. Initialize both student and frozen teacher from the Stage 0.5 bidirectional EMA at step 10500. LoRA rank and alpha 384. |
| [Camera-conditioned sampling](configs/sample.yaml) | Stage 2 NextGAN2 **G2500 EMA**, four denoising evaluations per chunk, eight GPUs on one node, streaming decode. |

Training uses four eight-GPU nodes, sequence parallelism 2, data parallelism 16, a per-replica microbatch of 1 and global batch 16. The preencoded clips have 158 frames at 1344 × 768 and 47 target latents. The tracker reads block 24 with 2 × 2 spatial pooling. Each student update uses one tracker update, self-gradient forcing with last-step-only gradients, a student learning rate of 2e-6, tracker learning rate 1e-5 and EMA decay 0.99. The training horizon is 4,000 updates. The sampler selects G2500. The reference EMA file has SHA-256 `5a5cbeaa63e77c887d3b758b7fb0ff6d655811d04dc54367fb6a03f0cad7cf18`.

## Assemble and install

Start in this directory. Use an absolute work path shared by all ranks. Assemble the training and sampling packages from the pinned upstream checkout. The assembler checks file hashes against the frozen source for the selected profile. The new or changed runtime modules are directly readable under [overlay](overlay/src/solarwm/backends/minimax_h3). Profile differences and the exact upstream revision are in [sources.json](sources.json). An assembly contains package code and packaging metadata. Use the pinned upstream checkout for its data preparation guides.

```bash
export WORK=/path/to/shared/solar-nextgan2
mkdir -p "$WORK"
export RELEASE="$PWD"
git clone https://github.com/Junchao-cs/SolarWM.git "$WORK/upstream"
git -C "$WORK/upstream" checkout 96b92a082ae860a082ad10e02b5d863857ccee4e
for profile in optimized sample; do
  python assemble.py --upstream "$WORK/upstream" --profile "$profile" --output "$WORK/$profile" || exit 1
done
```

Use a dedicated Linux Python 3.10 environment. The pinned upstream H3 environment uses CUDA 12.4, PyTorch 2.6.0 and the MiniMax-H3 modular pipeline. Install the CUDA wheels first, then the H3 dependencies and FlashAttention. The sample path also calls the system FFmpeg tools. Check the H3 encoder import before allocating GPUs.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e "${WORK}/optimized[train]" -r "$RELEASE/requirements-h3.txt"
python -m pip install --no-build-isolation flash-attn==2.8.3
python -c 'from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition'
ffmpeg -version
```

## Assets

All nodes need the same absolute paths to data, weights and a **shared writable output directory**. Prepare the base `SolarWM-h3-33B-base` and the `SolarWM-h3-33B-bid-stage0p5-158f` initialization from the [upstream model release](https://huggingface.co/junchaoh-cs/SolarWM-H3-33B). Use the `h3.158f.v1` preencoded data, indices and support files from the [SolarWM dataset](https://huggingface.co/datasets/junchaoh-cs/SolarWM-Data). Follow the pinned checkout's `docs/latent-wds.md` and `docs/backends/minimax-h3.md` for dataset access and preprocessing.

| Location under `$SOLAR_ASSETS` | Required contents |
| --- | --- |
| `models/base` | Unpacked base model, including transformer, VAE and conditioning components |
| `models/stage0p5` | Stage 0.5 checkpoint including EMA and native checkpoint metadata |
| `data/indices` | Index root containing the relative train/test gzip JSONLs named in the YAML |
| `data/cache` | Local WebDataset root. Preserve every shard's path relative to this root as recorded in the index. |
| `data/support` | `h3_silence_153_158_170.safetensors` and `encoder_contract.json` |

Verify the model shards, initialization, index files and encoder support files against [the training asset hashes](assets.sha256) with `(cd "$SOLAR_ASSETS" && sha256sum --check "$RELEASE/assets.sha256")`. The two index hashes identify the splits. The manifest covers their indices and model files, while the dataset release supplies the WebDataset shards. Use symlinks to existing assets if desired. The G2500 sampler requires a locally trained or separately supplied native NextGAN2 checkpoint with EMA. Preparing new prompts and first frames also requires the full `models/base/text_encoder` (Qwen3-VL), tokenizer, processor and VAE. The asset manifest covers the preencoded training inputs. The upstream Stage 2 DMD checkpoint has a different objective and step.

## Train or resume

Run these commands on each node. Set `NODE_RANK` to 0 through 3 and `MASTER_ADDR` to the reachable rendezvous host. The native config resolver also runs on CPU.

```bash
export SOLAR_ASSETS="$WORK/assets"
export SOLAR_OUTPUT="$WORK/runs/optimized"
export PYTHONPATH="$WORK/optimized/src"
config="$RELEASE/configs/train-optimized.yaml"

python -m solarwm config resolve --config "$config"
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 --module solarwm train --config "$config"
```

Training starts at G0 and runs for 4,000 generator updates. The trainer writes a full checkpoint every 100 updates, including the student, tracker, optimizers, EMA, per-rank RNG and reader state. To resume, point `SOLAR_RESUME` at a complete checkpoint from the same recipe and choose a fresh output directory on all four nodes.

```bash
export SOLAR_RESUME=/path/to/checkpoint_model_NNNNNN
export SOLAR_OUTPUT="$WORK/runs/resumed"
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 --module solarwm train --config "$RELEASE/configs/resume.yaml"
```

## Sample the G2500 EMA

Place a first image, UTF-8 prompt and a NumPy float64 camera-to-world trajectory of shape `[frames,4,4]` in a new case directory. Supply at least 22 frames. The source-length route uses every camera row and exports at the requested frame rate. The example encodes your first image and prompt before generation.

```bash
export PYTHONPATH="$WORK/sample/src"
export SOLAR_CASES="$WORK/my-case"
export SOLAR_CHECKPOINT="$WORK/runs/optimized/checkpoint_model_002500"
export SOLAR_OUTPUT="$WORK/results/my-case"
python "$RELEASE/make_demo_plan.py" --root "$SOLAR_CASES" --image "$SOLAR_CASES/first.png" \
  --camera "$SOLAR_CASES/camera.npy" --prompt "$SOLAR_CASES/prompt.txt" --fps 24 --seed 42
python -m solarwm config resolve --config "$RELEASE/configs/sample.yaml"
torchrun --standalone --nproc-per-node=8 --module solarwm infer --config "$RELEASE/configs/sample.yaml"
```

The sampler checks the checkpoint step and EMA selection. The completed run writes an MP4 and case metadata under the configured output root, plus `WORKER_COMPLETE.json`.
