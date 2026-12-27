# H3 FL2VA

Train a MiniMax-H3 generator to produce video and stereo audio conditioned on a prompt and two keyframes. The trainer uses the released Diffusers transformer and audio/video VAEs, PyTorch FSDP2 and the NextGAN2 objective. The same entry point prepares clips, trains adapters, restores optimizer state and generates EMA samples.

## Install

Use Linux x86_64 with a CUDA 13.2-compatible driver. The training configuration uses two nodes with eight B300 GPUs each, NCCL connectivity and a shared filesystem. Install the pinned packages on both nodes and download all components of the model at the specified revision. Model weights are distributed by [MiniMax](https://huggingface.co/MiniMaxAI/MiniMax-H3).

```bash
cd h3/training
python3.12 -m venv /shared/envs/h3
source /shared/envs/h3/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements.txt
hf download MiniMaxAI/MiniMax-H3 --revision 9ac0dd7aabc2c651fcf0ace4c00b2bffd9c8c8a6 \
    --local-dir /shared/models/MiniMax-H3
export MODEL=/shared/models/MiniMax-H3
```

Activate the environment in each launch shell. If the host image also supplies CUDA libraries, put the pinned wheel libraries first so the audio and video decoders load matching cuDNN components.

```bash
site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$site_packages/nvidia/cu13/lib:$site_packages/nvidia/cudnn/lib:$site_packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Run directly from this directory, or run `python export.py /shared/code/h3-fl2va` to assemble a standalone copy. The reference environment uses CPython 3.12.16, PyTorch 2.15.0+cu132, Diffusers 0.43.0 and FlashAttention 4. Run `python -m unittest discover -s tests -p test_diffusers_runtime.py` for a small CPU test of the transformer, both optimizers, checkpoint restoration and EMA.

## Prepare your clips

Create a JSONL manifest with one unique ID per clip. Paths are relative to the manifest. Each video must cover 124 frames at 24 fps and include audio for the same interval. Supply the last conditioning image. The optional first image defaults to the first video frame.

```json
{"sample_id":"clip-001","video":"clips/001.mp4","image":"frames/001-first.png","last_image":"frames/001-last.png","prompt":"A train crosses a bridge with rhythmic wheel sounds."}
```

Encode the inputs once. For a large collection, run the prepare command through `torchrun --standalone --nproc-per-node=8` on one node. Use a fresh cache directory on shared storage.

```bash
export CACHE=/shared/caches/my-clips
python run_fl2va.py prepare --model "$MODEL" --manifest /shared/data/clips.jsonl --cache "$CACHE"
python run_fl2va.py check --model "$MODEL" --cache "$CACHE"
```

## Train, resume and sample

Run the following in Bash on **both** hosts from the training directory. Set `MASTER_ADDR` to the hostname of node 0 and `NODE_RANK` to 0 or 1. Each process reads one clip per update, for a global batch of 16. Use a new output directory for each training launch.

```bash
launch=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK"
        --master-addr="$MASTER_ADDR" --master-port=29500 run_fl2va.py)
inputs=(--model "$MODEL" --cache "$CACHE")
"${launch[@]}" train "${inputs[@]}" --output /shared/runs/fl2va --steps 10000
```

To exercise the complete save/restore/sample path before a long run, execute all three commands on both hosts. `--steps` is the absolute target generator update. Each checkpoint includes both AdamW states, LoRA weights, the tracker, EMA and rank-local RNG. The completed update determines the next global batch. Restore requires the same model, cache, recipe and number of ranks.

```bash
"${launch[@]}" train "${inputs[@]}" --output /shared/runs/first --steps 1
"${launch[@]}" train "${inputs[@]}" --resume /shared/runs/first/checkpoints/00001 \
    --output /shared/runs/continued --steps 2
"${launch[@]}" sample "${inputs[@]}" --resume /shared/runs/continued/checkpoints/00002 \
    --output /shared/runs/ema-g2
```

For a short integration check on one B300, set `launch=(torchrun --standalone --nproc-per-node=1 run_fl2va.py)` and append `--single-gpu-check` to the three commands above. This runs the full model with a global batch of one. Resume these checkpoints in single-GPU mode.

The trainer writes `checkpoints/NNNNN/` every 250 generator updates and at the requested final update. A checkpoint is ready for restore when its `manifest.json` appears. Every 100 updates, `samples/<source>/NNNNN.mp4` contains the fixed EMA demo. The sample command writes one MP4 and a JSON file per source. With a custom cache it uses the first manifest entry. It decodes the finished MP4 to check the frame count and stereo 32 kHz track.

## Reference recipe

| Setting | Value |
| --- | --- |
| Generator | Full pretrained H3 with LoRA rank 128, alpha 128, AdamW LR 2e-6 |
| Tracker | FP32 joint vector tracker, AdamW LR 1e-5, one tracker update followed by one generator update |
| Representation | Zero-based block 24, local 2×2 spatial pooling, maximum 65,536 tokens, shared real/fake Gaussian noise |
| Schedule | Shared 1–4 step rollout cycle, 10,000 generator updates, EMA decay 0.999 |
| Distributed | BF16 transformer compute, FSDP2, 16 data-parallel ranks, sequence parallel size 1 |
| EMA demos | Four generator evaluations, seed 932771084 |

## Data and checkpoints

The public recipe trains on your own clips with the `--cache` commands above. The original run mixed self-generated, Ostris and SolarWM clips. Its data, sample selections and private cache paths are excluded. Use a fresh run for this version because the recipe digest is part of the resume identity.

For an existing multistream archive, `--asset-root DIR` takes the place of `--cache`. Supply your own `sources.json` and `reference_order.npz` inside DIR. The JSON provides `sources` and `validation_sources` with a name, cache directory and `extras.modality_mode` for each stream. Use `cache_dir` and `manifest` paths rooted at `$ASSET_ROOT`. Bind each training manifest by `source_bindings.train.<name>.manifest_sha256` and each validation clip by `source_bindings.validation.<name>.sample_id`. The integer arrays `source[step]` and `index[step, rank]` select the training stream and sample. The standard single-cache route needs neither file.

The sample command reads checkpoints produced by this trainer. For conversion options see the H3 inference guide in the repository.
